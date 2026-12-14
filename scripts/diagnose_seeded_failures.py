#!/usr/bin/env python3
"""Describe failures on an exact, replayable panel of game seeds.

This uses the full-info Rust step path, preserving the checkpoint's game flags.
It records actual Blind encounters, including repeated Antes, rather than
inferring encounters from the point at which a run eventually ended. The output
contains every counted game, not only losses. Failure signals are observations,
not causal explanations or proof that a different action would have won.

Example (CPU inference is the default):
    PYTHONPATH=python-env/src python scripts/diagnose_seeded_failures.py \
        --fast /path/ckpt.pt --episodes 1000 --seed 2026121401 --threads 2 \
        --out results/white_diagnosis.json

The current Rust full-info path writes EnvInfo before auto_forced transitions.
Checkpoints with auto_forced=True are rejected, rather than silently evaluated
with a different policy/environment configuration. No state snapshot API is
required: deterministic games can be replayed from their recorded initial seed.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BLIND_NAMES = {0: "small", 1: "big", 2: "boss"}
STAGE_NAMES = {0: "pre_blind", 1: "blind", 2: "post_blind", 3: "shop", 4: "end"}
# Rust BossBlind::to_int order; the IDs are also retained in the report.
BOSS_NAMES = [
    "The Hook", "The Wall", "The Wheel", "The Arm", "The Flint", "The Club", "The Window", "The Head",
    "The Goad", "The Psychic", "The Mouth", "The Eye", "The Plant", "The Serpent", "The Ox", "The House",
    "The Mark", "The Fish", "The Manacle", "The Pillar", "The Needle", "The Water", "Violet Vessel",
    "Crimson Heart", "Cerulean Bell", "Amber Acorn", "Verdant Leaf", "The Tooth",
]
RESOURCE_FIELDS = (
    "episode_step", "ante", "stage", "blind_type", "boss_blind_id", "chips", "blind_target",
    "plays_left", "discards_left", "money", "joker_count", "joker_slot_limit",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_seeds(values: Any, expected: int | None = None) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError("the seed panel must be a non-empty JSON list")
    if any(type(x) is not int or not 1 <= x < 2**64 for x in values):
        raise ValueError("every game seed must be an integer in [1, 2**64)")
    if len(set(values)) != len(values):
        raise ValueError("duplicate game seeds are not allowed in a diagnosis panel")
    if expected is not None and len(values) != expected:
        raise ValueError(f"seed file has {len(values)} seeds, but --episodes is {expected}")
    return values


def seed_batches(seeds: list[int], width: int):
    """Pad only the uncounted final slots; the requested sample size stays exact."""
    if width < 1:
        raise ValueError("batch width must be positive")
    for start in range(0, len(seeds), width):
        batch = seeds[start:start + width]
        yield batch, batch + [batch[-1]] * (width - len(batch))


def checkpoint_flags(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("auto_forced", False):
        raise ValueError(
            "auto_forced=True is not supported by this diagnostic: the current full-info Rust path "
            "can return EnvInfo from before forced transitions. No checkpoint flag was changed."
        )
    return {
        "deck": args.get("deck") or "red",
        "stake": args.get("stake") or "white",
        "compact_obs": bool(args.get("compact_obs", False)),
        "smart_tarot": bool(args.get("smart_tarot", False)),
        "auto_forced": False,
        "endless": bool(args.get("endless", False)),
        "disable_action_types": sorted(set(args.get("disable_action_types") or [])),
    }


def resources(info: dict[str, Any]) -> dict[str, int]:
    return {key: int(info[key]) for key in RESOURCE_FIELDS if key in info}


def wilson_interval(wins: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    p = wins / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


class EpisodeRecord:
    """An event ledger for a single counted game; no inferred encounters."""

    def __init__(self, seed: int, step_cap: int, save_actions: bool = False):
        self.seed = seed
        self.step_cap = step_cap
        self.save_actions = save_actions
        self.encounters: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self.actions: list[list[int]] = []
        self.action_counts: collections.Counter[int] = collections.Counter()
        self.policy_steps = 0

    def observe(self, before: dict[str, Any], after: dict[str, Any], done: bool,
                action_type: int, action_id: int) -> dict[str, Any] | None:
        self.policy_steps += 1
        self.action_counts[action_type] += 1
        if self.save_actions:
            self.actions.append([action_type, action_id])
        before_blind = before["stage"] == 1
        after_blind = after["stage"] == 1
        # Entering an empty Blind can terminate immediately, before an intermediate
        # stage=Blind row is observable. SELECT_BLIND is the actual entry action.
        entered_and_ended = (done and before["stage"] == 0 and action_type == 3
                             and after["last_action_type"] == 3
                             and after["blind_type"] in BLIND_NAMES)
        if (after_blind and not before_blind) or entered_and_ended:
            if self.current is not None:
                raise RuntimeError("a new Blind was entered before the prior encounter was closed")
            boss_id = int(after["boss_blind_id"]) if after["blind_type"] == 2 else -1
            self.current = {
                "encounter_index": len(self.encounters),
                "ante": int(after["ante"]),
                "blind": BLIND_NAMES[int(after["blind_type"])],
                "boss_id": boss_id,
                "boss": BOSS_NAMES[boss_id] if 0 <= boss_id < len(BOSS_NAMES) else None,
                "entry_state": resources(after),
                "outcome": "active",
            }
            self.encounters.append(self.current)
        if before_blind and self.current is None:
            raise RuntimeError("an active Blind has no recorded entry; refusing to infer a denominator")

        failed_encounter = None
        if self.current is not None:
            if after["blind_cleared"]:
                self.current.update(outcome="cleared", exit_state=resources(after))
                self.current = None
            elif done:
                if after["game_end"] == 1:
                    raise RuntimeError("game reported a win without clearing its active Blind")
                self.current.update(outcome="lost", exit_state=resources(after))
                failed_encounter = self.current
                self.current = None
            elif not after_blind:
                # Retain unexpected transitions as observations, never as clears.
                self.current.update(outcome="other_exit", exit_state=resources(after))
                self.current = None

        if not done:
            return None
        if after["game_end"] not in (1, 2):
            raise RuntimeError("done=True but EnvInfo has no terminal outcome (possibly stale full-info data)")
        won = after["game_end"] == 1
        reached_cap = not won and after["episode_step"] >= self.step_cap
        if won:
            category = "win"
        elif reached_cap:
            category = "step_limit_reached"
        elif (failed_encounter is not None and after["plays_left"] == 0
              and after["chips"] < after["blind_target"]):
            category = "hands_exhausted_below_target"
        else:
            category = "other_observed_loss"
        target = int(after["blind_target"])
        score_fraction = after["chips"] / target if failed_encounter is not None and target > 0 else None
        loss_location = None
        if not won:
            loss_location = {
                "ante": int(failed_encounter["ante"] if failed_encounter else after["ante"]),
                "blind": failed_encounter["blind"] if failed_encounter else None,
                "boss_id": failed_encounter["boss_id"] if failed_encounter else -1,
                "boss": failed_encounter["boss"] if failed_encounter else None,
                "pre_terminal_stage": STAGE_NAMES.get(int(before["stage"]), str(before["stage"])),
                "after_blind_clear": bool(after["blind_cleared"]),
            }
        record = {
            "seed": self.seed, "win": won, "ante": int(after["ante"]),
            "policy_steps": self.policy_steps,
            "terminal_category": category,
            "terminal_state": dict(after),
            "pre_terminal_state": dict(before),
            "loss_location": loss_location,
            "score_fraction_of_target_at_loss": score_fraction,
            "shortfall_fraction_at_loss": max(0.0, 1.0 - score_fraction) if score_fraction is not None else None,
            "action_type_counts": dict(sorted(self.action_counts.items())),
            "blind_encounters": self.encounters,
        }
        if self.save_actions:
            record["actions"] = self.actions
        return record


def number_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def shortfall_bucket(fraction: float | None) -> str:
    if fraction is None:
        return "not_available_or_outside_blind"
    if fraction <= 0:
        return "target_met"
    if fraction <= 0.10:
        return "(0%,10%]"
    if fraction <= 0.25:
        return "(10%,25%]"
    if fraction <= 0.50:
        return "(25%,50%]"
    return ">50%"


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if len({e["seed"] for e in episodes}) != len(episodes):
        raise ValueError("duplicate counted seeds in diagnosis results")
    lost = [e for e in episodes if not e["win"]]
    wins = len(episodes) - len(lost)
    hazards: dict[str, dict[str, Any]] = {}
    bosses: dict[str, dict[str, Any]] = {}
    for e in episodes:
        for encounter in e["blind_encounters"]:
            keys = [(hazards, f"ante {encounter['ante']} {encounter['blind']}")]
            if encounter["blind"] == "boss":
                keys.append((bosses, encounter["boss"] or f"unknown Boss {encounter['boss_id']}"))
            for table, key in keys:
                item = table.setdefault(key, {"encounters": 0, "cleared": 0, "lost": 0,
                                              "other_exit": 0, "active": 0, "game_seeds": set()})
                item["encounters"] += 1
                item[encounter["outcome"]] += 1
                item["game_seeds"].add(e["seed"])
    for table in (hazards, bosses):
        for item in table.values():
            item["games_encountered"] = len(item.pop("game_seeds"))
            item["losses_per_encounter"] = item["lost"] / item["encounters"]

    locations = collections.Counter()
    for e in lost:
        location = e["loss_location"]
        blind = location["blind"] or f"outside_blind:{location['pre_terminal_stage']}"
        locations[f"ante {location['ante']} {blind}"] += 1
    inside = [e for e in lost if e["loss_location"]["blind"] is not None]
    resource_summary = {
        field: number_summary([e["terminal_state"][field] for e in lost])
        for field in ("money", "joker_count", "plays_left", "discards_left", "episode_step")
    }
    return {
        "games": len(episodes), "wins": wins, "losses": len(lost),
        "win_rate": wins / len(episodes) if episodes else None,
        "win_rate_ci95": wilson_interval(wins, len(episodes)),
        "mean_ante": statistics.fmean(e["ante"] for e in episodes) if episodes else None,
        "terminal_categories": dict(collections.Counter(e["terminal_category"] for e in episodes)),
        "losses_by_ante": dict(sorted(collections.Counter(e["loss_location"]["ante"] for e in lost).items())),
        "losses_by_location": dict(locations),
        "hazard_by_ante_blind": hazards,
        "boss_hazard": dict(sorted(bosses.items(), key=lambda kv: (-kv[1]["lost"], kv[0]))),
        "observed_failure_signals": {
            "losses_inside_blinds": len(inside),
            "losses_outside_blinds": len(lost) - len(inside),
            "score_fraction_of_target": number_summary(
                [e["score_fraction_of_target_at_loss"] for e in inside
                 if e["score_fraction_of_target_at_loss"] is not None]),
            "shortfall_fraction_buckets": dict(collections.Counter(
                shortfall_bucket(e["shortfall_fraction_at_loss"]) for e in lost)),
            "remaining_discards": dict(sorted(collections.Counter(
                e["terminal_state"]["discards_left"] for e in lost).items())),
            "terminal_money_at_least_25": sum(e["terminal_state"]["money"] >= 25 for e in lost),
            "terminal_jokers_below_3": sum(e["terminal_state"]["joker_count"] < 3 for e in lost),
            "terminal_resource_summary": resource_summary,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", required=True, type=Path, help="trusted project checkpoint")
    parser.add_argument("--episodes", type=int, default=None, help="default 1000, or all seeds in --seed-file")
    parser.add_argument("--n-envs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261211, help="panel generator and Torch sampling seed")
    parser.add_argument("--seed-file", type=Path, help="JSON list, or object containing a 'seeds' list")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--deterministic", dest="deterministic", action="store_true")
    sampling.add_argument("--stochastic", dest="deterministic", action="store_false")
    parser.set_defaults(deterministic=True)
    parser.add_argument("--save-actions", action="store_true", help="also retain each policy action for exact replay")
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    if a.n_envs < 1 or a.threads < 1 or a.seed < 0 or (a.episodes is not None and a.episodes < 1):
        parser.error("episodes, n-envs and threads must be positive; seed must be non-negative")
    # Set this process's CPU pools before loading NumPy, Torch or the Rust module.
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(a.threads)
    try:
        import joker_env.fast_ppo  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(ROOT / "python-env" / "src"))
    import numpy as np
    import torch
    import joker_core
    from joker_env.fast_ppo import ActorCritic, actions_to_type_id, check_engine_compatible
    from joker_env.obs_schema import ACTION_TYPE_NAMES

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    if a.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    if a.seed_file:
        raw = json.loads(a.seed_file.read_text())
        seeds = validate_seeds(raw.get("seeds") if isinstance(raw, dict) else raw, a.episodes)
        seed_source = {"kind": "file", "path": str(a.seed_file), "sha256": sha256_file(a.seed_file)}
    else:
        # Same seed generation as scripts/eval_compare.py's exact-CRN path.
        seeds = validate_seeds([int(s) for s in np.random.default_rng(a.seed).integers(
            1, 1 << 62, size=a.episodes or 1000)])
        seed_source = {"kind": "numpy.default_rng.integers", "base_seed": a.seed,
                       "low_inclusive": 1, "high_exclusive": 1 << 62}

    before_stat = a.fast.stat()
    checkpoint_sha = sha256_file(a.fast)
    numpy_core = np._core if hasattr(np, "_core") else np.core
    safe = [np.dtype, numpy_core.multiarray.scalar,
            *[type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32", "bool")]]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(a.fast, map_location="cpu", weights_only=True)
    after_stat = a.fast.stat()
    if (before_stat.st_size, before_stat.st_mtime_ns) != (after_stat.st_size, after_stat.st_mtime_ns):
        raise RuntimeError("checkpoint changed while being read; use a completed, immutable checkpoint")
    check_engine_compatible(ck, f"diagnosis {a.fast}")
    flags = checkpoint_flags(ck["args"])
    if any(type(t) is not int or not 0 <= t < len(ACTION_TYPE_NAMES) for t in flags["disable_action_types"]):
        raise ValueError("invalid checkpoint disable_action_types")
    model = ActorCritic.from_checkpoint_args(ck["args"], flags["compact_obs"])
    model.load_state_dict(ck["model"])
    bad = [name for name, value in model.state_dict().items()
           if value.is_floating_point() and not bool(torch.isfinite(value).all())]
    if bad:
        raise ValueError(f"checkpoint has non-finite model tensors: {bad[:5]}")
    model.to(a.device).eval()
    width = min(a.n_envs, len(seeds))
    kwargs = {"seed": a.seed, "compact": flags["compact_obs"], "deck": flags["deck"], "stake": flags["stake"]}
    # Omitting disabled optional flags also permits engines before those flags
    # existed. Enabled flags are passed explicitly and never silently dropped.
    for key in ("smart_tarot", "endless"):
        if flags[key]:
            kwargs[key] = True
    env = joker_core.BatchEnv(width, **kwargs)
    int_fields, float_fields = list(joker_core.INT_FIELDS), list(joker_core.FLOAT_FIELDS)
    step_cap = 6000 if flags["endless"] else 1500
    drop = flags["disable_action_types"]

    def info(ints, floats, i):
        return {**{key: int(ints[i, k]) for k, key in enumerate(int_fields)},
                **{key: float(floats[i, k]) for k, key in enumerate(float_fields)}}

    records = []
    for batch_number, (batch, padded) in enumerate(seed_batches(seeds, width), 1):
        obs, mask, ints, floats = env.reset(seeds=padded)
        ledgers = [EpisodeRecord(seed, step_cap, a.save_actions) for seed in batch]
        completed: dict[int, dict[str, Any]] = {}
        iterations = 0
        while len(completed) < len(batch):
            iterations += 1
            if iterations > step_cap + 1:
                raise RuntimeError("a game exceeded the engine step cap without ending")
            if drop:
                mask[:, drop] = False
            if any(not bool(mask[i, :len(ACTION_TYPE_NAMES)].any()) for i in range(len(batch)) if i not in completed):
                raise RuntimeError("no policy action remains after applying checkpoint action restrictions")
            with torch.inference_mode():
                distribution, _ = model(torch.as_tensor(obs, device=a.device), torch.as_tensor(mask, device=a.device))
                actions = (distribution.mode() if a.deterministic else distribution.sample()).cpu().numpy()
            action_types, action_ids = actions_to_type_id(actions)
            old_ints, old_floats = ints, floats
            obs, mask, ints, floats, done, _ = env.step(
                np.ascontiguousarray(action_types, dtype=np.int64), np.ascontiguousarray(action_ids, dtype=np.int64))
            for i, ledger in enumerate(ledgers):
                if i in completed:
                    continue
                record = ledger.observe(info(old_ints, old_floats, i), info(ints, floats, i), bool(done[i]),
                                        int(action_types[i]), int(action_ids[i]))
                if record is not None:
                    completed[i] = record
        records.extend(completed[i] for i in range(len(batch)))
        if batch_number % 10 == 0 or len(records) == len(seeds):
            print(f"diagnosed {len(records)}/{len(seeds)} games", file=sys.stderr, flush=True)

    if len(records) != len(seeds) or [r["seed"] for r in records] != seeds:
        raise RuntimeError("diagnosis result does not exactly match the requested seed panel")
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    summary = summarize(records)
    report = {
        "schema_version": 1,
        "metadata": {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "script_sha256": sha256_file(Path(__file__)),
            "source_commit": git.stdout.strip() if git.returncode == 0 else None,
            "checkpoint": str(a.fast.resolve()), "checkpoint_sha256": checkpoint_sha,
            "checkpoint_steps": ck.get("num_timesteps"),
            "engine_version": str(joker_core.ENGINE_VERSION),
            "checkpoint_engine_version": ck.get("engine_version"), "checkpoint_layout": ck.get("layout"),
            "environment_flags": flags, "deterministic": a.deterministic,
            "torch_sampling_seed": a.seed, "seed_source": seed_source,
            "requested_episodes": len(seeds), "actual_episodes": len(records),
            "n_envs": width, "device": a.device, "threads": a.threads,
            "max_engine_steps": step_cap, "actions_recorded": a.save_actions,
            "action_type_names": list(ACTION_TYPE_NAMES),
            "int_fields": int_fields, "float_fields": float_fields,
            "notes": [
                "Observed failure signals are descriptive, not causal explanations.",
                "Hazard denominators count actual Blind encounters; skips are not encounters and repeated Antes count again.",
                "step_limit_reached is inferred from the terminal step counter; no explicit Rust termination-reason enum is exported.",
                "Terminal EnvInfo is not a cloneable full game/RNG snapshot.",
                "Matching observation layouts do not prove matching engine game behavior; compare recorded engine versions.",
            ],
        },
        "summary": summary,
        "episodes": records,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.out.with_name(a.out.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, a.out)
    print(json.dumps({"out": str(a.out), "games": summary["games"], "wins": summary["wins"],
                      "losses": summary["losses"], "win_rate": summary["win_rate"]}))


if __name__ == "__main__":
    main()
