#!/usr/bin/env python3
"""Run one bounded, matched fresh-vs-failure-replay training experiment.

There are no installation, queuing, checkpoint-selection, or publication steps.
All endpoints must finish before the previously unused holdout is evaluated.
The default six runs use 59,965,440 transitions in total: each nominal 10M
budget is rounded *down* to a complete 2048 x 16 rollout.

Example (run only after other GPU jobs have stopped):
    python scripts/run_failure_replay_pilot.py --checkpoint /path/base.pt \
        --failure-seeds /path/failure_seeds.json --out /path/pilot

--dry-run validates inputs and prints the plan without creating output files or
launching jobs. --resume-work verifies hashes of completed work before skipping
it. A partially trained interrupted job is deliberately not restarted: doing so
could exceed the transition budget, and trainer resume does not restore the
environment/RNG state. Complete endpoints can be recovered after interruption.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = 2048 * 16
MAX_TRANSITIONS = 60_000_000
TRAIN_SEEDS = [2026121411, 2026121421, 2026121431]
MODEL_EXPECTED = {
    "net_arch": [256, 256], "activation": "silu", "align_dims": 0,
    "value_mode": "mse", "compact_obs": True, "relevant_heads": True,
    "smart_tarot": True, "deck": "red", "stake": "white", "gamma": 0.997,
}
FALSE_DEFAULTS = (
    "auto_forced", "endless", "shared_trunk", "embed_small", "deep_sets",
    "entity_attention",
)


class PilotError(RuntimeError):
    """A failed invariant; stop rather than changing the experiment."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def plan_sha(plan: dict) -> str:
    identity = json.loads(json.dumps(plan))
    # Actual source hashes remain binding if a clean working tree is committed
    # between jobs without changing any executable content.
    identity["runtime"].pop("git_commit", None)
    return canonical_sha(identity)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise PilotError(f"Existing pinned input differs; refusing overwrite: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path), "size": path.stat().st_size, "sha256": file_sha(path)}


def verify_artifacts(items: list[dict[str, Any]]) -> None:
    if not items:
        raise PilotError("A completed job has no verified artifacts")
    for item in items:
        path = Path(item["path"])
        if (not path.is_file() or path.stat().st_size != item["size"]
                or file_sha(path) != item["sha256"]):
            raise PilotError(f"Completed artifact missing or changed: {path}")


def read_seed_pool(path: Path) -> tuple[list[int], bytes, dict[str, Any]]:
    raw = path.read_bytes()
    data = json.loads(raw)
    if isinstance(data, dict):
        if type(data.get("schema_version", 1)) is not int or data.get("schema_version", 1) != 1:
            raise PilotError("Failure manifest must use schema_version=1")
        seeds = data.get("seeds")
    else:
        seeds = data
    if (not isinstance(seeds, list) or not seeds
            or any(type(s) is not int or not 1 <= s < (1 << 64) for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise PilotError("Failure seeds must be a nonempty list of unique, nonzero u64 integers")
    return sorted(seeds), raw, data if isinstance(data, dict) else {}


def safe_load(path: Path, torch: Any, np: Any) -> dict[str, Any]:
    # Legacy checkpoints contain NumPy scalar metadata. Do not enable arbitrary
    # pickle execution merely to inspect a checkpoint.
    core = np._core if hasattr(np, "_core") else np.core
    safe = [np.dtype, core.multiarray.scalar,
            *[type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32", "bool")]]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("args"), dict):
        raise PilotError(f"Invalid fast_ppo checkpoint: {path}")
    return ck


def assert_finite(value: Any, torch: Any, np: Any, name: str) -> None:
    if isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise PilotError(f"Nonfinite checkpoint tensor: {name}")
    elif isinstance(value, np.ndarray):
        if not bool(np.isfinite(value).all()):
            raise PilotError(f"Nonfinite checkpoint array: {name}")
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise PilotError(f"Nonfinite checkpoint scalar: {name}")
    elif isinstance(value, dict):
        for key, item in value.items():
            assert_finite(item, torch, np, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            assert_finite(item, torch, np, f"{name}[{idx}]")


def checkpoint_info(path: Path, torch: Any, np: Any, fast: Any) -> tuple[dict, dict]:
    before = path.stat()
    digest = file_sha(path)
    ck = safe_load(path, torch, np)
    args = ck["args"]
    for key, expected in MODEL_EXPECTED.items():
        if args.get(key) != expected:
            raise PilotError(f"{path.name}: expected {key}={expected!r}, got {args.get(key)!r}")
    for key in FALSE_DEFAULTS:
        if args.get(key, False) is not False:
            raise PilotError(f"{path.name}: requires {key}=False")
    if args.get("hazard_coef", 0.0) != 0.0 or args.get("disable_action_types") != [0, 1, 2]:
        raise PilotError(f"{path.name}: unexpected hazard head or disabled action types")
    if ck.get("layout") != fast.layout_fingerprint():
        raise PilotError(f"{path.name}: checkpoint layout differs from the installed code")
    if not isinstance(ck.get("model"), dict) or not ck["model"]:
        raise PilotError(f"{path.name}: missing model state")
    for key in ("model", "optim", "reward_norm"):
        if key in ck:
            assert_finite(ck[key], torch, np, key)
    model = fast.ActorCritic.from_checkpoint_args(args, compact=True)
    model.load_state_dict(ck["model"], strict=True)
    reward = ck.get("reward_config")
    if not isinstance(reward, str) or not isinstance(json.loads(reward), dict):
        raise PilotError(f"{path.name}: checkpoint must embed its reward JSON text")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise PilotError(f"Checkpoint changed while being validated: {path}")
    info = {
        "path": str(path), "sha256": digest, "size": after.st_size,
        "engine_version": ck.get("engine_version"), "layout": ck.get("layout"),
        "num_timesteps": ck.get("num_timesteps"), "args": args,
        "finite_model_optimizer_reward_norm": True,
        "model_tensors": len(ck["model"]),
        "model_elements": sum(v.numel() for v in ck["model"].values()),
        "model_shapes": {k: list(v.shape) for k, v in ck["model"].items()},
        "reward_sha256": hashlib.sha256(reward.encode()).hexdigest(),
        "training_curriculum": ck.get("training_curriculum"),
    }
    return info, ck


def command_output(command: list[str]) -> str:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode:
        raise PilotError(f"Command failed ({result.returncode}): {shlex.join(command)}\n{result.stderr.strip()}")
    return result.stdout.strip()


def child_environment(repo: Path, out: Path) -> dict[str, str]:
    env = os.environ.copy()
    # Preserve isolated native wheels supplied through PYTHONPATH. Replacing the
    # path with only repo/src can silently load an older globally installed wheel.
    candidates = [str(repo / "python-env/src"), *env.get("PYTHONPATH", "").split(os.pathsep)]
    paths = list(dict.fromkeys(p for p in candidates if p))
    env.update({"PYTHONPATH": os.pathsep.join(paths), "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
                "JOKER_REWARD_CONFIG": str(out / "base_reward.json")})
    return env


def verify_child_engine(executable: str, repo: Path, env: dict[str, str], runtime: dict) -> None:
    probe = subprocess.run(
        [executable, "-c", "import json,pathlib,joker_core; "
         "print(json.dumps({'path':str(pathlib.Path(joker_core.__file__).resolve()),"
         "'version':str(joker_core.ENGINE_VERSION)}))"],
        cwd=repo, env=env, capture_output=True, text=True, check=False,
    )
    if probe.returncode:
        raise PilotError(f"Child interpreter cannot load joker_core: {probe.stderr.strip()}")
    data = json.loads(probe.stdout)
    if (data["path"] != runtime["engine_module_path"]
            or data["version"] != runtime["engine_version"]):
        raise PilotError(f"Child interpreter loads a different engine: {data}")


def gpu_inventory() -> list[dict[str, str]]:
    if not shutil.which("nvidia-smi"):
        return []
    text = command_output([
        "nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    fields = ["index", "name", "uuid", "memory_total_mib", "driver_version"]
    return [dict(zip(fields, (v.strip() for v in row)))
            for row in csv.reader(io.StringIO(text)) if row]


def ensure_gpu_idle() -> None:
    """Fail immediately; never wait for or terminate somebody else's work."""
    conflicts = []
    for proc in Path("/proc").glob("[0-9]*"):
        if int(proc.name) == os.getpid():
            continue
        try:
            args = [p.decode(errors="replace") for p in (proc / "cmdline").read_bytes().split(b"\0") if p]
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as exc:
            raise PilotError(f"Cannot inspect process {proc.name}; GPU-idle check is incomplete") from exc
        tokens = {Path(p).name for p in args}
        if "joker_env.fast_ppo" in args or tokens.intersection({
            "fast_ppo.py", "run_v010_master.py", "run_v010_phase1.py",
        }):
            conflicts.append({"pid": int(proc.name), "program": "existing training/orchestration process"})
    if shutil.which("nvidia-smi"):
        text = command_output([
            "nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        for row in csv.reader(io.StringIO(text)):
            if row and row[0].strip().isdigit() and int(row[0]) != os.getpid():
                conflicts.append({"pid": int(row[0]), "program": row[1].strip(),
                                  "gpu_memory_mib": row[2].strip()})
    if conflicts:
        raise PilotError(f"GPU is busy; no job was launched: {json.dumps(conflicts)}")


def code_hashes(repo: Path) -> dict[str, str]:
    paths = set((repo / "python-env/src/joker_env").rglob("*.py"))
    paths.update((repo / "rust-engine/src").rglob("*.rs"))
    paths.update((repo / "rust-engine/py/src").rglob("*.rs"))
    paths.update(repo / p for p in (
        "scripts/eval_compare.py", "scripts/run_failure_replay_pilot.py",
        "rust-engine/Cargo.toml", "rust-engine/Cargo.lock", "rust-engine/py/Cargo.toml",
    ))
    return {str(p.relative_to(repo)): file_sha(p) for p in sorted(paths) if p.is_file()}


def runtime_metadata(repo: Path, torch: Any, np: Any, core: Any, fast: Any) -> dict:
    core_path = Path(core.__file__).resolve()
    core_files = {core_path}
    if core_path.name == "__init__.py":
        core_files.update(core_path.parent.glob("*.so"))
        core_files.update(core_path.parent.glob("*.pyd"))
    try:
        commit = command_output(["git", "-C", str(repo), "rev-parse", "HEAD"])
    except PilotError:
        commit = None
    try:
        probe = core.BatchEnv(1, seed=1, compact=True, deck="red", stake="white",
                             smart_tarot=True, auto_forced=False)
        probe.set_start_mode("failure-replay", seed=1, failure_seeds=[1], failure_replay_p=0.25)
        feature = {"available": True}
    except (TypeError, ValueError, AttributeError) as exc:
        feature = {"available": False, "error": str(exc)}
    return {
        "python": sys.version, "python_executable": sys.executable,
        "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "numpy": np.__version__, "engine_version": fast.engine_version(),
        "layout": fast.layout_fingerprint(),
        "engine_module_path": str(core_path),
        "engine_files": {p.name: file_sha(p) for p in sorted(core_files)},
        "failure_replay_api": feature, "git_commit": commit,
        "source_files": code_hashes(repo),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                     "cpu_count": os.cpu_count(), "gpus": gpu_inventory()},
        "cuda_available": bool(torch.cuda.is_available()),
    }


def make_plan(a: argparse.Namespace, base: dict, pool: list[int], pool_raw: bytes,
              runtime: dict, np: Any) -> dict:
    if a.steps < ROLLOUT:
        raise PilotError(f"--steps must allow at least one {ROLLOUT}-transition rollout")
    if (not a.train_seeds or len(a.train_seeds) != len(set(a.train_seeds))
            or any(s <= 0 or s * 2 + 2 >= (1 << 64) for s in a.train_seeds)):
        raise PilotError("Train seeds must be distinct positive integers with valid derived u64 seeds")
    effective = a.steps // ROLLOUT * ROLLOUT
    if a.steps * 2 * len(a.train_seeds) > MAX_TRANSITIONS:
        raise PilotError("Requested training budget exceeds the fixed 60,000,000-transition cap")
    if a.holdout_seed < 0 or a.holdout_episodes <= 0:
        raise PilotError("Holdout seed must be nonnegative and episodes must be positive")
    panel = [int(s) for s in np.random.default_rng(a.holdout_seed).integers(
        1, 1 << 62, size=a.holdout_episodes)]
    if len(set(panel)) != len(panel):
        raise PilotError("Holdout panel contains duplicate game seeds")
    overlap = set(panel).intersection(pool)
    if overlap:
        raise PilotError(f"Failure training pool leaks {len(overlap)} holdout game seeds")
    if a.holdout_seed in a.train_seeds:
        raise PilotError("Holdout generator seed must differ from all training seeds")
    common = [
        a.python, "-m", "joker_env.fast_ppo", "--backend", "pyo3",
        "--net-arch", "256", "256", "--activation", "silu", "--align-dims", "0",
        "--n-envs", "2048", "--n-steps", "16", "--batch-size", "4096", "--n-epochs", "3",
        "--gamma", "0.997", "--gae-lambda", "0.95", "--value-mode", "mse", "--hazard-coef", "0",
        "--smart-tarot", "--compact-obs", "--disable-action-types", "0", "1", "2",
        "--relevant-heads", "--cuda-graph", "--amp", "--dynamic-loss-scale", "--double-buffer",
        "--zero-copy", "--pinned-rollout", "--init-weights", str(a.checkpoint),
        "--reward-config", str(a.out / "base_reward.json"), "--critic-warmup-iters", "10",
        "--learning-rate", "2e-5", "--lr-schedule", "cosine", "--lr-final", "5e-6",
        "--ent-coef", "0.005", "--ent-final", "0.002", "--deck", "red", "--stake", "white",
        "--torch-threads", "1", "--rayon-threads", "0", "--no-tensorboard",
        "--timesteps", str(effective), "--save-interval", str(effective),
    ]
    jobs = []
    for idx, seed in enumerate(a.train_seeds):
        order = ["fresh", "failure-replay"] if idx % 2 == 0 else ["failure-replay", "fresh"]
        for mode in order:
            job_id = f"seed_{seed}_{mode}"
            output = a.out / "train" / job_id
            cmd = common + ["--seed", str(seed), "--start-mode", mode, "--out", str(output)]
            if mode == "failure-replay":
                cmd += ["--failure-seeds-file", str(a.out / "failure_seeds.json"),
                        "--failure-replay-p", "0.25"]
            jobs.append({"id": job_id, "kind": "train", "mode": mode, "seed": seed,
                         "environment_half_seeds": [seed * 2, seed * 2 + 1],
                         "curriculum_half_seeds": [seed * 2 + 1, seed * 2 + 2],
                         "out": str(output), "checkpoint": str(output / "ckpt_latest.pt"),
                         "command": cmd, "command_shell_display": shlex.join(cmd)})
    # Evaluation uses exact per-game seed IDs; all training jobs precede this list.
    evaluations = []
    for job_id, checkpoint in [("base", str(a.checkpoint))] + [(j["id"], j["checkpoint"]) for j in jobs]:
        output = a.out / "eval" / job_id
        cmd = [a.python, str(a.repo / "scripts/eval_compare.py"), "--fast", checkpoint,
               "--episodes", str(a.holdout_episodes), "--n-envs", "100",
               "--seed", str(a.holdout_seed), "--deck", "red", "--stake", "white",
               "--deterministic", "--save-per-ep", str(output / "per_episode.json")]
        if job_id != "base":
            cmd += ["--compare-to", str(a.out / "eval/base/per_episode.json")]
        evaluations.append({"id": f"eval_{job_id}", "kind": "eval", "model_id": job_id,
                            "checkpoint": checkpoint, "out": str(output), "command": cmd,
                            "command_shell_display": shlex.join(cmd)})
    return {
        "schema_version": 1, "repo": str(a.repo), "out": str(a.out), "python": a.python,
        "base_checkpoint": base, "failure_manifest": {"source_path": str(a.failure_seeds),
            "file_sha256": hashlib.sha256(pool_raw).hexdigest(), "seed_pool_sha256": canonical_sha(pool),
            "seed_count": len(pool)},
        "runtime": runtime,
        "budget": {"requested_per_run": a.steps, "effective_per_run": effective,
                   "rollout_transitions": ROLLOUT, "train_runs": len(jobs),
                   "total_effective_transitions": effective * len(jobs), "cap": MAX_TRANSITIONS},
        "holdout": {"seed": a.holdout_seed, "episodes": a.holdout_episodes,
                    "seed_panel_sha256": canonical_sha(panel), "pool_overlap": 0,
                    "deterministic_policy": True, "n_envs": 100},
        "replay_p": 0.25, "train_seeds": a.train_seeds,
        "method": {"all_training_before_holdout": True, "endpoint_selection": "all_endpoints",
                   "training_deterministic_algorithms": False,
                   "rng_note": "Seeds pair training RNGs; CUDA and interrupted runs are not bitwise reproducibility guarantees.",
                   "resume_partial_training": "refuse; environment and RNG snapshots are unavailable"},
        "jobs": jobs + evaluations,
    }


def verify_inputs(plan: dict) -> None:
    for path, expected in [
        (Path(plan["base_checkpoint"]["path"]), plan["base_checkpoint"]["sha256"]),
        (Path(plan["out"]) / "failure_seeds.json", plan["failure_manifest"]["file_sha256"]),
        (Path(plan["out"]) / "base_reward.json", plan["base_checkpoint"]["reward_sha256"]),
    ]:
        if file_sha(path) != expected:
            raise PilotError(f"Pinned experiment input changed: {path}")
    if code_hashes(Path(plan["repo"])) != plan["runtime"]["source_files"]:
        raise PilotError("Training/evaluation source changed after the plan was fixed")
    engine_dir = Path(plan["runtime"]["engine_module_path"]).parent
    for name, expected in plan["runtime"]["engine_files"].items():
        if file_sha(engine_dir / name) != expected:
            raise PilotError("Installed engine files changed after the plan was fixed")


def validate_endpoint(job: dict, plan: dict, torch: Any, np: Any, fast: Any) -> dict:
    info, ck = checkpoint_info(Path(job["checkpoint"]), torch, np, fast)
    args = ck["args"]
    if not isinstance(ck.get("optim"), dict) or not isinstance(ck.get("reward_norm"), dict):
        raise PilotError("Endpoint is missing optimizer or reward normalizer state")
    expected = {
        "num_timesteps": plan["budget"]["effective_per_run"],
    }
    if ck.get("num_timesteps") != expected["num_timesteps"]:
        raise PilotError(f"{job['id']}: partial or excessive endpoint ({ck.get('num_timesteps')} steps)")
    common = {
        "seed": job["seed"], "torch_seed": job["seed"], "start_mode": job["mode"],
        "init_weights": plan["base_checkpoint"]["path"], "resume": None,
        "n_envs": 2048, "n_steps": 16, "batch_size": 4096, "n_epochs": 3,
        "timesteps": plan["budget"]["effective_per_run"], "critic_warmup_iters": 10,
        "gae_lambda": 0.95, "learning_rate": 2e-5, "lr_schedule": "cosine", "lr_final": 5e-6,
        "ent_coef": 0.005, "ent_final": 0.002, "cuda_graph": True, "amp": True,
        "dynamic_loss_scale": True, "double_buffer": True, "zero_copy": True,
        "pinned_rollout": True, "epoch_graph": False, "backend": "pyo3",
        "reward_config": str(Path(plan["out"]) / "base_reward.json"),
    }
    for key, value in common.items():
        if args.get(key) != value:
            raise PilotError(f"{job['id']}: endpoint {key} differs from the plan")
    if info["reward_sha256"] != plan["base_checkpoint"]["reward_sha256"]:
        raise PilotError("Endpoint reward differs from the base reward")
    if ck.get("engine_version") != plan["runtime"]["engine_version"]:
        raise PilotError("Endpoint engine version differs from the recorded runtime")
    if job["mode"] == "failure-replay":
        metadata = ck.get("training_curriculum") or {}
        for key, value in {"mode": "failure-replay", "replay_p": 0.25, "starts_at": "ante_1",
                           "seed_pool_sha256": plan["failure_manifest"]["seed_pool_sha256"],
                           "file_sha256": plan["failure_manifest"]["file_sha256"],
                           "seed_count": plan["failure_manifest"]["seed_count"]}.items():
            if metadata.get(key) != value:
                raise PilotError(f"Failure replay endpoint metadata differs: {key}")
        if metadata.get("replayed_resets_this_process", 0) <= 0:
            raise PilotError("Failure replay endpoint records no replayed resets")
    elif ck.get("training_curriculum") is not None:
        raise PilotError("Fresh control unexpectedly contains curriculum metadata")
    return info


def validate_evaluation(job: dict, plan: dict) -> dict:
    output = Path(job["out"])
    summary = json.loads((output / "summary.json").read_text())
    per_ep = json.loads((output / "per_episode.json").read_text())
    rows = per_ep.get("episodes", [])
    holdout = plan["holdout"]
    seeds = [r.get("seed") for r in rows]
    if (len(rows) != holdout["episodes"] or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds) or canonical_sha(seeds) != holdout["seed_panel_sha256"]):
        raise PilotError(f"{job['id']}: holdout game seed IDs/count/order differ from the fixed panel")
    for key, expected in {"seed": holdout["seed"], "n_envs": 100, "deck": "red", "stake": "white"}.items():
        if per_ep.get(key) != expected:
            raise PilotError(f"{job['id']}: unexpected per-episode metadata {key}")
    for row in rows:
        if type(row.get("win")) is not bool or not all(
            isinstance(row.get(k), (float, int)) and math.isfinite(row[k]) for k in ("ante", "ret", "len")
        ):
            raise PilotError(f"{job['id']}: malformed/nonfinite per-episode result")
    metrics = summary.get("fast", {})
    for key, expected in {"episodes": len(rows), "exact_crn": True, "deck": "red", "stake": "white"}.items():
        if metrics.get(key) != expected:
            raise PilotError(f"{job['id']}: summary {key} differs from the requested evaluation")
    if summary.get("engine_version") != plan["runtime"]["engine_version"]:
        raise PilotError("Holdout evaluation used a different engine")
    if not math.isclose(metrics.get("win_rate", -1), sum(r["win"] for r in rows) / len(rows), abs_tol=1e-12):
        raise PilotError("Summary win rate disagrees with the saved episodes")
    if job["model_id"] != "base":
        comparison = summary.get("crn_paired_vs_base", {})
        if comparison.get("n_paired") != len(rows) or comparison.get("seed_aligned") is not True:
            raise PilotError("Evaluation lacks a complete seed-aligned comparison against base")
    # json.dumps with allow_nan=False also catches nonfinite derived metrics/CIs.
    json.dumps(summary, allow_nan=False)
    return summary


def execute_job(job: dict, state: dict, ledger: dict, ledger_path: Path,
                env: dict[str, str], torch: Any, np: Any, fast: Any) -> None:
    plan = ledger["plan"]
    output = Path(job["out"])
    if state["status"] == "complete":
        verify_artifacts(state["artifacts"])
        return
    if state["status"] != "pending":
        if job["kind"] == "train" and Path(job["checkpoint"]).is_file():
            # A child can finish between its parent's last write and interruption.
            # Validate the endpoint; never pretend its unknown return code was 0.
            info = validate_endpoint(job, plan, torch, np, fast)
            info_path = output / "endpoint_metadata.json"
            write_once(info_path, (json.dumps(info, indent=2, allow_nan=False) + "\n").encode())
            items = [artifact(Path(job["checkpoint"])), artifact(info_path)]
            if (output / "train.log").is_file():
                items.append(artifact(output / "train.log"))
            state.update(status="complete", recovered_at=utc_now(), artifacts=items,
                         recovery="validated complete endpoint; original process return code retained")
            atomic_json(ledger_path, ledger)
            return
        if job["kind"] == "train":
            raise PilotError(f"{job['id']} was interrupted/failed. Partial work is preserved; automatic retraining "
                             "or overwriting is forbidden. Review its ledger and define a new budget explicitly.")
        # A completed evaluation can also outlive its runner. A genuinely partial
        # evaluation is preserved in a separate directory before an explicit
        # --resume-work retries it; no training transitions are repeated.
        try:
            summary = validate_evaluation(job, plan)
            items = [artifact(output / name) for name in ("summary.json", "per_episode.json", "stderr.log")]
        except (OSError, ValueError, KeyError, PilotError):
            previous = {k: v for k, v in state.items() if k != "attempt_history"}
            if output.exists():
                preserved = output.with_name(output.name + ".interrupted_" + dt.datetime.now(
                    dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
                output.rename(preserved)
                previous["preserved_output"] = str(preserved)
            history = state.get("attempt_history", []) + [previous]
            state.clear()
            state.update(status="pending", attempt_history=history)
            atomic_json(ledger_path, ledger)
        else:
            state.update(status="complete", recovered_at=utc_now(), evaluation=summary,
                         artifacts=items, recovery="validated complete evaluation; original return code retained")
            atomic_json(ledger_path, ledger)
            return
    if output.exists() and any(output.iterdir()):
        raise PilotError(f"Unverified existing job output; refusing overwrite: {output}")
    verify_inputs(plan)
    ensure_gpu_idle()
    output.mkdir(parents=True, exist_ok=True)
    state.update(status="running", started_at=utc_now(), ended_at=None, returncode=None,
                 command=job["command"], hardware={"gpus": gpu_inventory()}, runner_pid=os.getpid())
    atomic_json(ledger_path, ledger)
    print(f"[{utc_now()}] {job['id']}\n{job['command_shell_display']}", flush=True)
    child = None
    old_handler = signal.getsignal(signal.SIGTERM)

    def interrupted(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        stdout_path = output / ("train.log" if job["kind"] == "train" else "summary.json")
        stderr_path = output / "stderr.log"
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            child = subprocess.Popen(job["command"], cwd=plan["repo"], env=env,
                                     stdout=stdout, stderr=stderr, start_new_session=True)
            state["child_pid"] = child.pid
            atomic_json(ledger_path, ledger)
            state["returncode"] = child.wait()
        state["ended_at"] = utc_now()
        if state["returncode"] != 0:
            raise PilotError(f"{job['id']} failed with exit code {state['returncode']}; see {stderr_path}")
        if job["kind"] == "train":
            info = validate_endpoint(job, plan, torch, np, fast)
            info_path = output / "endpoint_metadata.json"
            write_once(info_path, (json.dumps(info, indent=2, allow_nan=False) + "\n").encode())
            items = [artifact(Path(job["checkpoint"])), artifact(info_path)]
        else:
            state["evaluation"] = validate_evaluation(job, plan)
            items = [artifact(output / "per_episode.json")]
        state.update(status="complete", artifacts=items + [artifact(stdout_path), artifact(stderr_path)])
        atomic_json(ledger_path, ledger)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                state["returncode"] = child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                state["returncode"] = child.wait()
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     ended_at=utc_now(), error=f"{type(exc).__name__}: {exc}")
        ledger["status"] = "stopped"
        atomic_json(ledger_path, ledger)
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--failure-seeds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    parser.add_argument("--holdout-seed", type=int, default=2026121403)
    parser.add_argument("--holdout-episodes", type=int, default=3000)
    parser.add_argument("--resume-work", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    a = parse_args()
    executable = shutil.which(a.python)
    if executable is None:
        raise PilotError(f"Python interpreter not found: {a.python}")
    a.python = os.path.abspath(executable)
    # Keep venv path identity: resolving symlinks here would mistake a venv
    # interpreter for the system Python whose executable it links to.
    if a.python != os.path.abspath(sys.executable):
        os.execve(a.python, [a.python, str(Path(__file__).resolve()), *sys.argv[1:]], os.environ.copy())
    for key in ("checkpoint", "failure_seeds", "out", "repo"):
        setattr(a, key, getattr(a, key).resolve())
    sys.path.insert(0, str(a.repo / "python-env/src"))
    import numpy as np
    import torch
    import joker_core
    from joker_env import fast_ppo as fast

    torch.set_num_threads(1)
    pool, pool_raw, manifest = read_seed_pool(a.failure_seeds)
    base, ck = checkpoint_info(a.checkpoint, torch, np, fast)
    if manifest.get("source_checkpoint_sha256", base["sha256"]) != base["sha256"]:
        raise PilotError("Failure manifest was generated from a different checkpoint")
    runtime = runtime_metadata(a.repo, torch, np, joker_core, fast)
    if manifest.get("engine_version", runtime["engine_version"]) != runtime["engine_version"]:
        raise PilotError("Failure manifest was generated using different engine rules")
    plan = make_plan(a, base, pool, pool_raw, runtime, np)
    env = child_environment(a.repo, a.out)
    plan["child_environment"] = {key: env.get(key) for key in (
        "PYTHONPATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONUNBUFFERED",
        "JOKER_REWARD_CONFIG", "RAYON_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
        "CUBLAS_WORKSPACE_CONFIG",
    )}
    verify_child_engine(a.python, a.repo, env, runtime)
    if a.dry_run:
        print(json.dumps({"dry_run": True, "launches_jobs": False, "plan": plan}, indent=2, allow_nan=False))
        return
    if not runtime["cuda_available"]:
        raise PilotError("CUDA is required for this pilot; no jobs launched and no dependencies installed")
    if not runtime["failure_replay_api"]["available"]:
        raise PilotError("Installed joker_core lacks the failure-replay API; build/install the intended wheel first")
    ensure_gpu_idle()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".pilot.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PilotError("Another runner owns this output directory") from exc
        ledger_path = a.out / "ledger.json"
        # Git commit is descriptive: hashes of actual code, engine binaries,
        # interpreter/dependencies, inputs, GPU identity and commands are binding.
        fingerprint = plan_sha(plan)
        if ledger_path.exists():
            if not a.resume_work:
                raise PilotError("Output already contains a ledger; use --resume-work to verify and continue")
            ledger = json.loads(ledger_path.read_text())
            if (ledger.get("plan_sha256") != fingerprint
                    or plan_sha(ledger["plan"]) != fingerprint):
                raise PilotError("Inputs, settings, source, dependencies or hardware differ from the recorded plan")
            if set(ledger["jobs"]) != {j["id"] for j in plan["jobs"]}:
                raise PilotError("Ledger job IDs differ from the recorded plan")
            for state in ledger["jobs"].values():
                if state.get("status") not in {"pending", "running", "complete", "failed", "interrupted"}:
                    raise PilotError("Unknown job status in ledger")
                if state["status"] == "complete":
                    verify_artifacts(state["artifacts"])
        else:
            if a.resume_work:
                raise PilotError("--resume-work requires an existing ledger")
            if any(p.name != ".pilot.lock" for p in a.out.iterdir()):
                raise PilotError("Output is nonempty without a ledger; refusing to reuse it")
            ledger = {"schema_version": 1, "created_at": utc_now(), "status": "planned",
                      "plan_sha256": fingerprint, "plan": plan,
                      "jobs": {j["id"]: {"status": "pending"} for j in plan["jobs"]}}
            atomic_json(ledger_path, ledger)
        write_once(a.out / "base_reward.json", ck["reward_config"].encode())
        write_once(a.out / "failure_seeds.json", pool_raw)
        ledger.update(status="running", last_started_at=utc_now())
        atomic_json(ledger_path, ledger)
        for job in ledger["plan"]["jobs"]:
            if job["kind"] == "eval" and any(
                ledger["jobs"][j["id"]]["status"] != "complete"
                for j in ledger["plan"]["jobs"] if j["kind"] == "train"
            ):
                raise PilotError("All training endpoints must complete before any holdout evaluation")
            if job["kind"] == "eval":
                for training_job in ledger["plan"]["jobs"]:
                    if training_job["kind"] == "train":
                        verify_artifacts(ledger["jobs"][training_job["id"]]["artifacts"])
            execute_job(job, ledger["jobs"][job["id"]], ledger, ledger_path, env, torch, np, fast)
        ledger.update(status="complete", completed_at=utc_now())
        atomic_json(ledger_path, ledger)
        print(json.dumps({"status": "complete", "ledger": str(ledger_path), "budget": plan["budget"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (PilotError, OSError, ValueError) as exc:
        print(f"Pilot stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
