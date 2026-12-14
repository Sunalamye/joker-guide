#!/usr/bin/env python3
"""CPU-only causal probe on saved diagnosis actions, never on a holdout panel.

Select the first 50 eligible losses in ascending game-seed order. Reproduce the
entire recorded trajectory before replaying its prefix and replacing the fatal
PLAY_BEST with one DISCARD_BEST. Then resume the unchanged base deterministic
policy until that same Blind clears or the game terminates. A recovered Blind
is not a claimed whole-run win. No trainer, reward, or native engine is changed.

The intervention is conditional on hindsight (the recorded last play was fatal).
It is a diagnostic counterfactual, not an implementable policy or an estimate of
the population effect of always discarding before the last hand.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PLAY_BEST = 17
DISCARD_BEST = 18


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def write_report(path: Path, report: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def selected_candidates(episodes: list[dict], limit: int) -> tuple[list[dict], list[dict]]:
    eligible = [e for e in episodes if e.get("win") is False
                and e["terminal_state"]["discards_left"] > 0
                and e.get("shortfall_fraction_at_loss") is not None
                and 0 <= e["shortfall_fraction_at_loss"] <= 0.10]
    eligible.sort(key=lambda e: e["seed"])
    return eligible, eligible[:limit]


def summarize(report: dict) -> dict:
    rows = report["episodes"]
    verified = [r for r in rows if r.get("original_replay_exact")]
    branches = [r for r in verified if r.get("branch", {}).get("evaluated")]
    outcomes = collections.Counter(r["branch"]["blind_outcome"] for r in branches)
    rescued = [r for r in branches if r["branch"]["blind_outcome"] == "cleared"]
    return {
        "eligible_losses": report["selection"]["eligible_count"],
        "selected_count": len(report["selection"]["selected_game_seeds"]),
        "processed_count": len(rows), "exact_replays": len(verified),
        "evaluated_branches": len(branches), "blind_outcomes": dict(outcomes),
        "blinds_rescued": len(rescued),
        "blind_rescue_fraction_within_evaluated_selected_cases": (
            len(rescued) / len(branches)
            if branches and report["status"] not in ("replay_mismatch_stopped", "error") else None),
        "whole_run_wins_observed_at_same_blind_endpoint": sum(
            r["branch"].get("whole_run_win") is True for r in branches),
        "whole_run_outcome_unknown_after_blind_clear": sum(
            r["branch"].get("whole_run_win") is None for r in branches),
        "rescued_game_seeds": [r["seed"] for r in rescued],
        "interpretation": "Only this preselected diagnostic subset and this one intervention. "
                          "A Blind rescue is not an inferred whole-run win; no population extrapolation.",
    }


def main() -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=540)
    a = parser.parse_args()
    if not 1 <= a.limit <= 50 or a.threads < 1 or not 0 < a.max_seconds <= 600:
        parser.error("limit must be 1..50, threads positive, and max-seconds within (0, 600]")
    if a.out.exists():
        parser.error("output already exists; preserve it and choose a new path")
    for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(a.threads)
    sys.path.insert(0, str(ROOT / "python-env/src"))
    import numpy as np
    import torch
    import joker_core
    from joker_env.fast_ppo import ActorCritic, actions_to_type_id, check_engine_compatible
    from diagnose_seeded_failures import checkpoint_flags

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    diagnosis = json.loads(a.diagnosis.read_text())
    metadata = diagnosis["metadata"]
    if not metadata.get("actions_recorded") or metadata.get("deterministic") is not True:
        raise ValueError("Requires a deterministic training diagnosis with saved actions")
    if metadata.get("seed_source", {}).get("base_seed") != 2026121401:
        raise ValueError("This bounded probe is restricted to the preregistered training diagnostic panel")
    if str(joker_core.ENGINE_VERSION) != metadata["engine_version"]:
        raise ValueError("Installed engine version differs from the diagnosis")
    if digest(a.checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Base checkpoint SHA differs from the diagnosis")
    core = np._core if hasattr(np, "_core") else np.core
    safe = [np.dtype, core.multiarray.scalar,
            *[type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32", "bool")]]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    check_engine_compatible(ck, "last-hand discard probe")
    flags = checkpoint_flags(ck["args"])
    if flags != metadata["environment_flags"]:
        raise ValueError("Checkpoint flags differ from the diagnosis")
    if (list(joker_core.INT_FIELDS) != metadata["int_fields"]
            or list(joker_core.FLOAT_FIELDS) != metadata["float_fields"]):
        raise ValueError("Engine EnvInfo field layout differs from the diagnosis")
    model = ActorCritic.from_checkpoint_args(ck["args"], flags["compact_obs"])
    model.load_state_dict(ck["model"], strict=True)
    model.to("cpu").eval()
    for name, tensor in model.state_dict().items():
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Nonfinite model tensor {name}")
    eligible, candidates = selected_candidates(diagnosis["episodes"], a.limit)
    if len({e["seed"] for e in diagnosis["episodes"]}) != len(diagnosis["episodes"]):
        raise ValueError("Diagnosis contains duplicate game seeds")
    if any(len(e.get("actions", [])) != e["policy_steps"] for e in candidates):
        raise ValueError("Selected game is missing its complete recorded action sequence")
    env = joker_core.BatchEnv(
        1, seed=2026121401, compact=flags["compact_obs"], deck=flags["deck"], stake=flags["stake"],
        endless=flags["endless"], smart_tarot=flags["smart_tarot"], auto_forced=flags["auto_forced"],
    )
    ints_names, floats_names = list(joker_core.INT_FIELDS), list(joker_core.FLOAT_FIELDS)

    def info(ints, floats):
        return {**{k: int(ints[0, i]) for i, k in enumerate(ints_names)},
                **{k: float(floats[0, i]) for i, k in enumerate(floats_names)}}

    def step(action):
        return env.step(np.asarray([action[0]], dtype=np.int64), np.asarray([action[1]], dtype=np.int64))

    def time_check():
        if time.monotonic() - started >= a.max_seconds:
            raise TimeoutError("fixed CPU time budget reached")

    def replay(episode, prefix_only=False):
        obs, mask, ints, floats = env.reset(seeds=[episode["seed"]])
        before = info(ints, floats)
        count = len(episode["actions"]) - int(prefix_only)
        for idx, action in enumerate(episode["actions"][:count]):
            time_check()
            if action[0] in flags["disable_action_types"] or not bool(mask[0, action[0]]):
                raise ValueError(f"Recorded action {idx} is no longer legal")
            before = info(ints, floats)
            obs, mask, ints, floats, done, _ = step(action)
            if bool(done[0]) and (prefix_only or idx != count - 1):
                raise ValueError(f"Replay terminated early at action {idx}")
        after = info(ints, floats)
        if prefix_only:
            expected, actual = episode["pre_terminal_state"], after
        else:
            expected, actual = episode["terminal_state"], after
            if not bool(done[0]) or before != episode["pre_terminal_state"]:
                raise ValueError("Replay terminal flag or pre-terminal state differs")
            if (episode["win"] != (after["game_end"] == 1)
                    or episode["ante"] != after["ante"] or episode["policy_steps"] != after["episode_step"]):
                raise ValueError("Replay win/Ante/length differs")
        if expected != actual:
            changes = {k: {"recorded": expected.get(k), "replay": actual.get(k)}
                       for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)}
            raise ValueError(f"Replay full state mismatch: {changes}")
        return obs, mask, ints, floats

    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    native = Path(joker_core.__file__).resolve()
    native_files = [native, *native.parent.glob("*.so")] if native.name == "__init__.py" else [native]
    report = {
        "schema_version": 1, "status": "running",
        "metadata": {
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "device": "cpu",
            "threads": a.threads, "max_seconds": a.max_seconds,
            "diagnosis_path": str(a.diagnosis.resolve()), "diagnosis_sha256": digest(a.diagnosis),
            "checkpoint_sha256": metadata["checkpoint_sha256"], "engine_version": str(joker_core.ENGINE_VERSION),
            "checkpoint_engine_version": ck.get("engine_version"), "environment_flags": flags,
            "engine_files": {str(p): digest(p) for p in native_files},
            "source_commit": git.stdout.strip(), "script_sha256": digest(Path(__file__)),
            "deterministic_policy": True, "torch_version": str(torch.__version__),
            "numpy_version": np.__version__, "reads_holdout": False,
        },
        "selection": {
            "source_games": len(diagnosis["episodes"]),
            "source_losses": sum(not e["win"] for e in diagnosis["episodes"]),
            "criteria": "loss AND terminal discards_left > 0 AND 0 <= score shortfall <= 10%",
            "ordering": "ascending numeric game seed", "eligible_count": len(eligible),
            "requested_limit": a.limit, "selected_game_seeds": [e["seed"] for e in candidates],
            "selected_before_replay_or_branch_outcomes": True,
        },
        "intervention": {
            "replace_fatal_action": "PLAY_BEST", "insert_once": "DISCARD_BEST",
            "continuation": "unchanged base checkpoint deterministic policy",
            "stop": "the same Blind clears, game ends, or fixed CPU deadline",
            "whole_run_continuation_after_blind_clear": False,
            "hindsight_selected": True,
        },
        "episodes": [],
        "limitations": [
            "Cases are selected using the original failure outcome and are not a random sample of all failures.",
            "An inserted discard changes hand/deck/Joker state and future RNG consumption; this intervention's net effect is measured.",
            "Continuation may itself choose additional discards; only the first inserted discard is forced.",
            "Clearing this Blind does not establish an eventual full-run win unless the engine terminates with a win at this endpoint.",
            "The forced action uses hindsight and is not a deployable decision rule. Training and holdout are unchanged.",
        ],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_report(a.out, report)  # Commit the exact selected list before outcomes.
    try:
        for episode in candidates:
            time_check()
            row = {"seed": episode["seed"], "original_loss_location": episode["loss_location"],
                   "original_shortfall": episode["shortfall_fraction_at_loss"],
                   "original_terminal_state": episode["terminal_state"],
                   "original_pre_terminal_state": episode["pre_terminal_state"],
                   "original_replay_exact": False}
            report["episodes"].append(row)
            try:
                replay(episode)
                row["original_replay_exact"] = True
                row["verified_fields"] = "entire terminal/pre-terminal EnvInfo, done, win, Ante, engine step count"
                obs, mask, ints, floats = replay(episode, prefix_only=True)
                row["prefix_replay_exact"] = True
            except ValueError as exc:
                row["replay_error"] = str(exc)
                report["status"] = "replay_mismatch_stopped"
                break
            state = info(ints, floats)
            if episode["actions"][-1][0] != PLAY_BEST or state["stage"] != 1 or state["plays_left"] != 1:
                row["branch"] = {"evaluated": False, "reason": "original fatal action is not the last-hand PLAY_BEST"}
            elif DISCARD_BEST in flags["disable_action_types"] or not bool(mask[0, DISCARD_BEST]):
                row["branch"] = {"evaluated": False, "reason": "DISCARD_BEST is not legal under the unchanged flags"}
            else:
                trace = []
                action = [DISCARD_BEST, 0]
                row["branch"] = {"evaluated": False, "trace": trace}
                while True:
                    time_check()
                    before = info(ints, floats)
                    obs, mask, ints, floats, done, _ = step(action)
                    after = info(ints, floats)
                    trace.append({"action": action, "forced": len(trace) == 0, "after_state": after})
                    if after["blind_cleared"] or bool(done[0]) or after["stage"] != 1:
                        if after["blind_cleared"]:
                            outcome = "cleared"
                        elif bool(done[0]):
                            outcome = "lost"
                        else:
                            outcome = "unexpected_exit"
                        row["branch"].update(
                            evaluated=True, blind_outcome=outcome, endpoint_state=after,
                            continuation_steps=len(trace), whole_run_ended=bool(done[0]),
                            whole_run_win=(after["game_end"] == 1) if bool(done[0]) else None,
                        )
                        break
                    if (after["ante"], after["blind_type"], after["boss_blind_id"]) != (
                        state["ante"], state["blind_type"], state["boss_blind_id"]
                    ):
                        raise ValueError("Branch changed Blind identity without an observed clear/end")
                    mask[:, flags["disable_action_types"]] = False
                    with torch.inference_mode():
                        distribution, _ = model(torch.as_tensor(obs), torch.as_tensor(mask))
                        ats, aids = actions_to_type_id(distribution.mode().numpy())
                    action = [int(ats[0]), int(aids[0])]
            report["summary"] = summarize(report)
            write_report(a.out, report)
            print(json.dumps({"processed": len(report["episodes"]), "selected": len(candidates),
                              "seed": episode["seed"], "branch": row.get("branch", {}).get("blind_outcome")}), flush=True)
        else:
            report["status"] = "complete"
    except TimeoutError as exc:
        report.update(status="time_budget_reached", stopped_reason=str(exc))
    except Exception as exc:
        report.update(status="error", stopped_reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["summary"] = summarize(report)
        report["metadata"].update(elapsed_seconds=time.monotonic() - started,
                                  finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        write_report(a.out, report)
    print(json.dumps({"out": str(a.out), "status": report["status"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
