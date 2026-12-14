#!/usr/bin/env python3
"""Plan bounded 0.11 ablations; training requires the explicit --execute flag.

Examples (the first command never trains)::

    python scripts/run_v011_experiments.py --out /content/v011-screen
    python scripts/run_v011_experiments.py --out /content/v011-screen --execute

The source and native build are frozen at execution, each run starts from scratch
in its own empty directory, and only a verified completed endpoint is evaluated.
Evaluation uses one fresh development panel, never a final holdout.  The runner
does not choose a champion or publish models.  B0 -> B1 is an execution bundle;
Score/Blind/Mask/Cross/Pointer comparisons change one declared factor at a time.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python-env/src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_compare import evaluation_protocol

PLAN_SCHEMA_VERSION = 2

VARIANTS = {
    "B0": {
        "parent": None,
        "change": "corrected legacy Entity Self-Attention",
        "options": {},
    },
    "B1": {
        "parent": "B0",
        "change": "execution bundle: AMP + encoder AMP + direct inputs",
        "options": {"amp": True, "encoder_amp": True, "entity_direct": True},
    },
    "score": {
        "parent": "B1",
        "change": "single executed-hand score auxiliary",
        "options": {"aux_score_coef": 0.1},
    },
    "blind": {
        "parent": "B1",
        "change": "delayed Blind outcome auxiliary",
        "options": {"aux_blind_coef": 0.1},
    },
    "B2": {
        "parent": "B1",
        "change": "presence mask + masked pooling",
        "options": {"entity_mask": True},
    },
    "cross": {
        "parent": "B2",
        "change": "inventory-context cross attention, unchanged tokens",
        "options": {"entity_cross": True},
    },
    "pointer": {
        "parent": "B2",
        "change": "entity-aligned action heads",
        "options": {"pointer_head": True},
    },
}
SOURCE_ROOTS = (
    "python-env/src",
    "python-env/pyproject.toml",
    "python-env/uv.lock",
    "rust-engine/src",
    "rust-engine/py/src",
    "rust-engine/Cargo.toml",
    "rust-engine/Cargo.lock",
    "rust-engine/py/Cargo.toml",
    "rust-engine/py/Cargo.lock",
    "scripts",
    "configs/reward",
    "proto",
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value: Any) -> str:
    return digest(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def runtime_manifest() -> dict[str, Any]:
    from joker_env.training_contract import source_manifest

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = source_manifest({}, device)
    manifest.pop("architecture", None)
    manifest.pop("architecture_fingerprint", None)
    listed = (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                *SOURCE_ROOTS,
            ]
        )
        .decode()
        .split("\0")
    )
    manifest["production_hashes"] = {
        name: digest((ROOT / name).read_bytes())
        for name in sorted(set(listed))
        if name and (ROOT / name).is_file()
    }
    manifest["production_dirty"] = bool(
        subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                *SOURCE_ROOTS,
            ],
            text=True,
        ).strip()
    )
    manifest["numpy"] = np.__version__
    manifest["cuda_available"] = torch.cuda.is_available()
    try:
        import joker_core

        manifest["native_engine_version"] = joker_core.ENGINE_VERSION
        manifest["native_event_schema"] = getattr(
            joker_core, "EVENT_SCHEMA_VERSION", None
        )
    except ImportError:
        manifest["native_engine_version"] = None
        manifest["native_event_schema"] = None
    return manifest


def variant_options(name: str) -> dict[str, Any]:
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name}")
    variant = VARIANTS[name]
    result = variant_options(variant["parent"]) if variant["parent"] else {}
    return {**result, **variant["options"]}


def seed_value(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(
            "game seeds must be exact integers or decimal strings, never floats"
        )
    if isinstance(value, str) and not value.isdecimal():
        raise ValueError("game seeds must be decimal strings")
    result = int(value)
    if not 0 < result < 2**64:
        raise ValueError("game seed outside native uint64 range")
    return result


def excluded_seeds(paths: list[Path]) -> tuple[set[int], list[dict[str, Any]]]:
    excluded: set[int] = set()
    files = []
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        rows = (
            data.get("seeds", data.get("episodes")) if isinstance(data, dict) else data
        )
        if not isinstance(rows, list):
            raise ValueError(
                f"{path}: expected a seed list or episodes containing seed IDs"
            )
        seeds = {
            seed_value(row["seed"] if isinstance(row, dict) else row) for row in rows
        }
        excluded.update(seeds)
        files.append(
            {
                "path": str(path.resolve()),
                "sha256": digest(raw),
                "unique_games": len(seeds),
            }
        )
    return excluded, files


def arguments(config: dict[str, Any]) -> list[str]:
    result = []
    for name, value in config.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(flag)
            elif name in ("tensorboard", "normalize_advantage", "dynamic_loss_scale"):
                result.append("--no-" + name.replace("_", "-"))
        elif isinstance(value, list):
            result.extend([flag, *map(str, value)])
        elif value is not None:
            result.extend([flag, str(value)])
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly run the frozen protocol; otherwise only write a plan",
    )
    parser.add_argument(
        "--purpose", choices=("screening", "smoke"), default="screening"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS)
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=[2026121451, 2026121461, 2026121471],
    )
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--max-total-steps", type=int, default=120_000_000)
    parser.add_argument("--max-wall-seconds", type=int, default=21600)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-epochs", type=int, default=3)
    parser.add_argument("--net-arch", nargs="+", type=int, default=[512, 512, 256])
    parser.add_argument(
        "--reward-config",
        type=Path,
        default=ROOT / "configs/reward/terminal_focus.json",
    )
    parser.add_argument("--deck", default="red")
    parser.add_argument("--stake", default="white")
    parser.add_argument("--auto-forced", action="store_true")
    parser.add_argument("--smart-tarot", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--compile-update", action="store_true")
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--rayon-threads", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--development-seed", type=int, default=2026121491)
    parser.add_argument("--eval-episodes", type=int, default=512)
    parser.add_argument("--eval-n-envs", type=int, default=32)
    parser.add_argument(
        "--exclude-seeds",
        type=Path,
        action="append",
        default=[],
        help="Known prior game panels; reject any actual seed overlap",
    )
    return parser


def build_plan(
    a: argparse.Namespace, *, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    if not a.train_seeds or any(
        type(seed) is not int or not 0 <= seed < 2**63 for seed in a.train_seeds
    ):
        raise ValueError("training seeds must be exact nonnegative int63 values")
    if type(a.development_seed) is not int or not 0 <= a.development_seed < 2**64:
        raise ValueError("development seed must be an exact nonnegative uint64 value")
    if len(set(a.variants)) != len(a.variants) or len(set(a.train_seeds)) != len(
        a.train_seeds
    ):
        raise ValueError("variants and training seeds must be unique")
    if a.purpose == "screening" and len(a.train_seeds) < 3:
        raise ValueError(
            "screening requires at least 3 training seeds; use --purpose smoke for engineering checks"
        )
    if (
        a.purpose == "screening"
        and a.device == "cpu"
        and any(name != "B0" for name in a.variants)
    ):
        raise ValueError(
            "B1 AMP performance screening requires CUDA; CPU execution is smoke-only"
        )
    for name in a.variants:
        parent = VARIANTS[name]["parent"]
        if parent is not None and parent not in a.variants:
            raise ValueError(
                f"variant {name} requires its direct comparison {parent} in the same protocol"
            )
    integers = (
        a.steps,
        a.max_total_steps,
        a.max_wall_seconds,
        a.n_envs,
        a.n_steps,
        a.batch_size,
        a.n_epochs,
        a.eval_episodes,
        a.eval_n_envs,
        a.torch_threads,
        a.rayon_threads,
        *a.net_arch,
    )
    if not integers or min(integers) <= 0:
        raise ValueError(
            "budgets, batch dimensions, thread counts, and network widths must be positive"
        )
    rollout = a.n_envs * a.n_steps
    if rollout % a.batch_size:
        raise ValueError("batch_size must divide n_envs * n_steps")
    if a.compile_update and not a.cuda_graph:
        raise ValueError("--compile-update requires --cuda-graph")
    if a.cuda_graph and a.device != "cuda":
        raise ValueError("CUDA graphs require --device cuda")
    steps = ((a.steps + rollout - 1) // rollout) * rollout
    total = steps * len(a.variants) * len(a.train_seeds)
    if total > a.max_total_steps:
        raise ValueError(
            f"rounded training budget {total:,} exceeds cap {a.max_total_steps:,}"
        )
    raw_reward = a.reward_config.read_bytes()
    json.loads(raw_reward)
    # Same generator and integer range as eval_compare._make_eval_seeds; the
    # evaluator's actual output seed IDs are verified before results are accepted.
    games = [
        int(s)
        for s in np.random.default_rng(a.development_seed).integers(
            1, 1 << 62, size=a.eval_episodes
        )
    ]
    if len(set(games)) != len(games):
        raise ValueError("generated development game seeds are not unique")
    excluded, exclusion_files = excluded_seeds(a.exclude_seeds)
    if set(games) & excluded:
        raise ValueError(
            "development panel overlaps a supplied previous/holdout game panel"
        )
    manifest = runtime_manifest() if manifest is None else manifest
    common = {
        "backend": "pyo3",
        "compact_obs": True,
        "entity_attention": True,
        "zero_copy": True,
        "record_events": True,
        "relevant_heads": True,
        "disable_action_types": [0, 1, 2],
        "auto_forced": a.auto_forced,
        "smart_tarot": a.smart_tarot,
        "deck": a.deck,
        "stake": a.stake,
        "n_envs": a.n_envs,
        "n_steps": a.n_steps,
        "batch_size": a.batch_size,
        "n_epochs": a.n_epochs,
        "net_arch": a.net_arch,
        "activation": "tanh",
        "align_dims": 64,
        "learning_rate": 3e-4,
        "lr_schedule": "constant",
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "clip_range_vf": 0.2,
        "ent_coef": 0.06,
        "ent_final": 0.025,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "target_kl": 0.02,
        "normalize_advantage": True,
        "value_mode": "mse",
        "reward_norm": "welford",
        "start_mode": "fresh",
        "hazard_coef": 0.0,
        "aux_score_coef": 0.0,
        "aux_blind_coef": 0.0,
        "aux_batch_size": 256,
        "aux_max_age": 8,
        "aux_max_pending": 32768,
        "aux_max_ready": 32768,
        "amp": False,
        "encoder_amp": False,
        "amp_dtype": a.amp_dtype,
        "entity_direct": False,
        "entity_mask": False,
        "entity_cross": False,
        "entity_hand_pool": False,
        "pointer_head": False,
        "cuda_graph": a.cuda_graph,
        "compile_update": a.compile_update,
        "rayon_threads": a.rayon_threads,
        "torch_threads": a.torch_threads,
        "tensorboard": False,
        "reward_config": str(a.reward_config.resolve()),
        "timesteps": steps,
        "save_interval": steps,
    }
    frozen_eval_protocol = evaluation_protocol(
        common,
        deck=a.deck,
        stake=a.stake,
        deterministic=True,
        n_envs=a.eval_n_envs,
        seed=a.development_seed,
    )
    if a.device == "cpu":
        # run_process hides CUDA from CPU children, including on a GPU host.
        frozen_eval_protocol.update(device="cpu", gpu=None)
    out = a.out.resolve()
    order = [name for name in VARIANTS if name in a.variants]
    jobs = []
    for seed in a.train_seeds:
        for name in order:
            directory = out / f"seed_{seed}" / name
            config = {
                **common,
                **variant_options(name),
                "seed": seed,
                "out": str(directory / "train"),
            }
            checkpoint = directory / "train/ckpt_latest.pt"
            episodes = directory / "development_episodes.json"
            evaluation = [
                sys.executable,
                str(ROOT / "scripts/eval_compare.py"),
                "--fast",
                str(checkpoint),
                "--episodes",
                str(a.eval_episodes),
                "--n-envs",
                str(a.eval_n_envs),
                "--seed",
                str(a.development_seed),
                "--deterministic",
                "--deck",
                a.deck,
                "--stake",
                a.stake,
                "--save-per-ep",
                str(episodes),
            ]
            parent = VARIANTS[name]["parent"]
            if parent:
                evaluation.extend(
                    [
                        "--compare-to",
                        str(
                            out / f"seed_{seed}" / parent / "development_episodes.json"
                        ),
                    ]
                )
            jobs.append(
                {
                    "id": f"seed_{seed}/{name}",
                    "variant": name,
                    "training_seed": seed,
                    "direct_comparison": parent,
                    "change": VARIANTS[name]["change"],
                    "directory": str(directory),
                    "checkpoint": str(checkpoint),
                    "episodes": str(episodes),
                    "expected_args": config,
                    "train_command": [
                        sys.executable,
                        "-m",
                        "joker_env.fast_ppo",
                        *arguments(config),
                    ],
                    "eval_command": evaluation,
                }
            )
    plan = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "purpose": a.purpose,
        "initialization": "independent fresh runs; no resume or pretrained-weight advantage",
        "device_requested": a.device,
        "output": str(out),
        "manifest": manifest,
        "budget": {
            "requested_steps_per_run": a.steps,
            "rollout_quantum": rollout,
            "steps_per_run": steps,
            "training_steps_total": total,
            "max_total_steps": a.max_total_steps,
            "max_wall_seconds": a.max_wall_seconds,
            "evaluation_games_total": len(jobs) * a.eval_episodes,
        },
        "reward": {
            "path": str(a.reward_config.resolve()),
            "sha256": digest(raw_reward),
        },
        "development_panel": {
            "role": "development_only",
            "base_seed": a.development_seed,
            "n_envs": a.eval_n_envs,
            "game_seeds": [str(seed) for seed in games],
            "panel_sha256": canonical_hash([str(seed) for seed in sorted(games)]),
            "excluded_panels": exclusion_files,
            "known_panel_overlap_checked": bool(exclusion_files),
            "final_holdout": "not supplied or executed; freeze candidate before a new final holdout",
        },
        "evaluation_protocol": frozen_eval_protocol,
        "selection_rule": "evaluate only final verified endpoints; no best-checkpoint selection or automatic promotion",
        "common_args": common,
        "jobs": jobs,
    }
    plan["protocol_id"] = canonical_hash(plan)
    return plan


def verify_endpoint(
    path: Path, job: dict[str, Any], plan: dict[str, Any]
) -> dict[str, Any]:
    """Reject partial/stale/foreign endpoints before any evaluation is launched."""
    if not path.is_file():
        raise ValueError("training did not produce a checkpoint")
    checkpoint_bytes = path.read_bytes()
    checkpoint = torch.load(
        io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=False
    )
    expected = plan["budget"]["steps_per_run"]
    if checkpoint.get("num_timesteps") != expected:
        raise ValueError(
            "checkpoint is incomplete or exceeds the frozen endpoint budget"
        )
    saved = checkpoint["args"]
    for key, value in job["expected_args"].items():
        if saved.get(key) != value:
            raise ValueError(f"checkpoint configuration differs at {key}")
    counters = checkpoint.get("training_state", {}).get("counters", {})
    if counters.get("ppo_updates_completed", 0) <= 0:
        raise ValueError("checkpoint has no completed PPO optimizer updates")
    if not checkpoint.get("model") or any(
        not torch.isfinite(p).all() for p in checkpoint["model"].values()
    ):
        raise ValueError("checkpoint weights are absent or non-finite")
    provenance = checkpoint.get("provenance", {})
    manifest = plan["manifest"]
    for key in ("source_sha", "source_hashes", "native_extension_hashes"):
        if provenance.get(key) != manifest.get(key):
            raise ValueError(f"checkpoint provenance differs at {key}")
    text = checkpoint.get("reward_config")
    if not isinstance(text, str) or digest(text.encode()) != plan["reward"]["sha256"]:
        raise ValueError("checkpoint used a different reward configuration")
    return {
        "checkpoint_sha256": digest(checkpoint_bytes),
        "policy_decisions": expected,
        "native_transitions": checkpoint.get("training_state", {}).get(
            "native_transitions"
        ),
        "optimizer_counters": counters,
    }


def validate_eval_panel(
    path: Path, plan: dict[str, Any], endpoint: dict[str, Any]
) -> dict[str, Any]:
    """Bind valid outcomes to the exact planned protocol and verified checkpoint."""
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 2
    ):
        raise ValueError("evaluation payload requires schema_version 2")
    protocol = plan["evaluation_protocol"]
    if canonical_hash(data.get("protocol")) != canonical_hash(protocol):
        raise ValueError("evaluation protocol differs from the frozen plan")
    panel = plan["development_panel"]
    if (
        str(data.get("seed")) != str(panel["base_seed"])
        or type(data.get("n_envs")) is not int
        or data["n_envs"] != panel["n_envs"]
        or data.get("deck") != protocol["deck"]
        or data.get("stake") != protocol["stake"]
    ):
        raise ValueError("evaluation sampling or environment metadata differs")
    if data.get("checkpoint_sha256") != endpoint["checkpoint_sha256"]:
        raise ValueError(
            "evaluation checkpoint hash differs from the verified endpoint"
        )
    rows = data.get("episodes")
    if (
        not isinstance(rows, list)
        or not rows
        or any(not isinstance(row, dict) for row in rows)
    ):
        raise ValueError("evaluation episodes must be a nonempty row list")
    actual = [str(seed_value(row.get("seed"))) for row in rows]
    if actual != panel["game_seeds"]:
        raise ValueError(
            "evaluation did not use the frozen ordered development game panel"
        )
    panel_hash = canonical_hash([str(seed) for seed in sorted(map(seed_value, actual))])
    if data.get("panel_sha256") != panel_hash or panel_hash != panel["panel_sha256"]:
        raise ValueError(
            "evaluation panel hash differs from the actual frozen seed panel"
        )
    for row in rows:
        if type(row.get("win")) is not bool:
            raise ValueError("evaluation win must be a boolean")
        for name in ("ante", "ret"):
            value = row.get(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"evaluation {name} must be a finite numeric value")
        if type(row.get("len")) is not int or row["len"] < 0:
            raise ValueError("evaluation len must be a nonnegative integer")
        row["seed"] = str(seed_value(row["seed"]))
    write_json(path, data)  # 保存無損十進字串，避免之後經JS JSON解析失真。
    return data


def validate_eval_summary(evaluation: dict[str, Any], payload: dict[str, Any]) -> None:
    """A stale stdout summary must not replace the validated per-game results."""
    result = evaluation.get("fast")
    rows = payload["episodes"]
    if (
        not isinstance(result, dict)
        or type(result.get("episodes")) is not int
        or result["episodes"] != len(rows)
        or result.get("exact_crn") is not True
        or result.get("deck") != payload["deck"]
        or result.get("stake") != payload["stake"]
        or evaluation.get("engine_version") != payload["protocol"]["engine_version"]
    ):
        raise ValueError(
            "evaluation summary metadata differs from the validated outcomes"
        )
    expected = {
        "win_rate": float(np.mean([row["win"] for row in rows])),
        "mean_ante": float(np.mean([row["ante"] for row in rows])),
        "mean_return": float(np.mean([row["ret"] for row in rows])),
        "mean_len": float(np.mean([row["len"] for row in rows])),
    }
    for name, value in expected.items():
        actual = result.get(name)
        if (
            type(actual) not in (int, float)
            or not math.isfinite(actual)
            or not math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError(
                f"evaluation summary {name} differs from the validated outcomes"
            )


def unchanged(plan: dict[str, Any]) -> None:
    now = runtime_manifest()
    frozen = plan["manifest"]
    for key in (
        "source_sha",
        "production_hashes",
        "native_extension_hashes",
        "python",
        "torch",
        "numpy",
        "cuda",
        "gpu",
    ):
        if now.get(key) != frozen.get(key):
            raise ValueError(f"frozen execution environment changed: {key}")
    reward = Path(plan["reward"]["path"])
    if digest(reward.read_bytes()) != plan["reward"]["sha256"]:
        raise ValueError("frozen reward configuration changed")


def run_process(command: list[str], log: Path, device: str, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("protocol wall-time budget exhausted")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "python-env/src")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with ExitStack() as stack:
        stream = stack.enter_context(log.open("w", encoding="utf-8"))
        # The evaluator's stdout is parsed as JSON. Warnings on stderr are
        # diagnostic output, not part of that structured result.
        stderr = (
            stack.enter_context(
                log.with_suffix(".stderr.log").open("w", encoding="utf-8")
            )
            if log.suffix == ".json"
            else subprocess.STDOUT
        )
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=stderr,
            start_new_session=os.name == "posix",
        )
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
            raise TimeoutError(
                "wall-time cap reached; partial checkpoint is not an evaluation endpoint"
            )
    if code != 0:
        raise RuntimeError(f"child process failed with status {code}; see {log}")


def execute_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Run sequentially under both step and wall-time caps; no implicit resumes."""
    if plan.get("schema_version") != PLAN_SCHEMA_VERSION or not isinstance(
        plan.get("evaluation_protocol"), dict
    ):
        raise ValueError(
            "stale protocol schema; regenerate and review a new dry-run plan"
        )
    if plan["manifest"].get("production_dirty"):
        raise ValueError(
            "commit production source before --execute; dry-run planning is allowed while editing"
        )
    if plan.get("protocol_id") != canonical_hash(
        {key: value for key, value in plan.items() if key != "protocol_id"}
    ):
        raise ValueError(
            "plan integrity differs from protocol_id; regenerate the dry-run plan"
        )
    if (
        not plan["manifest"].get("native_extension_hashes")
        or plan["manifest"].get("native_event_schema") != 1
    ):
        raise ValueError("execution requires the verified 0.11 native event build")
    if plan["device_requested"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; no training started")
    out = Path(plan["output"])
    if (out / "protocol.json").exists() or any(
        Path(job["directory"]).exists() for job in plan["jobs"]
    ):
        raise ValueError(
            "execution directories already exist; use a new --out, never silently resume or repeat budget"
        )
    unchanged(plan)
    frozen = {**plan, "frozen_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "protocol.json", frozen)
    ledger: dict[str, Any] = {
        "protocol_id": plan["protocol_id"],
        "status": "running",
        "completed_jobs": [],
        "failed_job": None,
    }
    write_json(out / "ledger.json", ledger)
    deadline = time.monotonic() + plan["budget"]["max_wall_seconds"]
    for job in plan["jobs"]:
        try:
            unchanged(plan)
            directory = Path(job["directory"])
            directory.mkdir(parents=True, exist_ok=False)
            started = time.monotonic()
            run_process(
                job["train_command"],
                directory / "train.log",
                plan["device_requested"],
                deadline,
            )
            endpoint = verify_endpoint(Path(job["checkpoint"]), job, plan)
            train_seconds = time.monotonic() - started
            unchanged(plan)
            run_process(
                job["eval_command"],
                directory / "eval.json",
                plan["device_requested"],
                deadline,
            )
            unchanged(plan)
            payload = validate_eval_panel(Path(job["episodes"]), plan, endpoint)
            evaluation = json.loads((directory / "eval.json").read_text())
            validate_eval_summary(evaluation, payload)
            record = {
                "id": job["id"],
                "train_seconds": train_seconds,
                "endpoint": endpoint,
                "development": evaluation,
                "development_payload_sha256": digest(
                    Path(job["episodes"]).read_bytes()
                ),
            }
            write_json(directory / "endpoint.json", record)
            ledger["completed_jobs"].append(record)
            write_json(out / "ledger.json", ledger)
        except Exception as error:
            ledger["status"] = "stopped"
            ledger["failed_job"] = {
                "id": job["id"],
                "error": str(error),
                "type": type(error).__name__,
            }
            write_json(out / "ledger.json", ledger)
            raise
    ledger["status"] = "completed_development_screen"
    write_json(out / "ledger.json", ledger)
    return ledger


def main() -> None:
    args = build_parser().parse_args()
    plan = build_plan(args)
    path = args.out.resolve() / "protocol_plan.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("protocol_id") != plan["protocol_id"] and args.execute:
            raise ValueError(
                "plan changed since review; create a new dry-run plan/output before execution"
            )
    write_json(path, plan)
    if args.execute:
        ledger = execute_plan(plan)
        print(
            json.dumps(
                {
                    "status": ledger["status"],
                    "jobs": len(ledger["completed_jobs"]),
                    "output": str(args.out),
                }
            )
        )
    else:
        print(
            json.dumps(
                {
                    "status": "dry_run_no_training",
                    "plan": str(path),
                    "jobs": len(plan["jobs"]),
                    "training_steps_cap_usage": plan["budget"]["training_steps_total"],
                    "requires": "--execute",
                }
            )
        )


if __name__ == "__main__":
    main()
