#!/usr/bin/env python3
"""Summarize a completed, downloaded failure-replay pilot without running models.

    python scripts/summarize_failure_replay_pilot.py --pilot /path/pilot --out summary.json

Only NumPy and the standard library are needed. Keep ledger.json and the train/
and eval/ directory structure; recorded remote absolute paths are relocated to
--pilot. Endpoint checkpoints are optional: their recorded hashes are checked
against the ledger, and their bytes are also checked when downloaded.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import math
from pathlib import Path, PurePosixPath
import runpy
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STEPS_PER_RUN = 9_994_240
EPISODES = 3_000
BOOTSTRAPS = 5_000
BOOTSTRAP_SEED = 20_261_214


class SummaryError(ValueError):
    """Incomplete or inconsistent inputs must not produce an experiment result."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SummaryError(message)


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    require(isinstance(data, dict), f"Expected a JSON object: {path}")
    json.dumps(data, allow_nan=False)
    return data


def load_helpers(plan: dict) -> tuple[dict, dict]:
    # The runner has only standard-library imports; importing it launches no job.
    runner = runpy.run_path(str(ROOT / "scripts/run_failure_replay_pilot.py"),
                            run_name="_pilot_summary_validation")
    recorded = plan["runtime"]["source_files"]
    for name in ("scripts/run_failure_replay_pilot.py", "scripts/eval_compare.py"):
        require(runner["file_sha"](ROOT / name) == recorded.get(name),
                f"Use the experiment's recorded source version: {name}")
    # Reuse the actual numeric functions without importing eval_compare's Torch
    # and native-engine dependencies. No statistical function is copied here.
    source = ROOT / "scripts/eval_compare.py"
    names = {"wilson", "mcnemar_exact_p", "crn_paired_compare", "_make_eval_seeds"}
    nodes = [node for node in ast.parse(source.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in nodes} == names, "Evaluation statistic helpers are missing")
    stats: dict[str, Any] = {"np": np, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), stats)
    return runner, stats


def relocate(recorded: str, remote_root: str, local_root: Path) -> Path:
    try:
        relative = PurePosixPath(recorded).relative_to(PurePosixPath(remote_root))
    except ValueError as exc:
        raise SummaryError(f"Artifact is outside the recorded pilot root: {recorded}") from exc
    require(".." not in relative.parts, f"Invalid artifact path: {recorded}")
    return local_root.joinpath(*relative.parts)


def artifact_for(state: dict, recorded: str) -> dict:
    matches = [item for item in state.get("artifacts", []) if item.get("path") == recorded]
    require(len(matches) == 1, f"Expected one ledger artifact for {recorded}")
    return matches[0]


def verify_artifact(path: Path, item: dict, file_sha: Any) -> None:
    require(path.is_file(), f"Required artifact is missing: {path}")
    require(path.stat().st_size == item["size"] and file_sha(path) == item["sha256"],
            f"Artifact bytes differ from the completed ledger: {path}")


def elapsed(state: dict) -> float | None:
    if not state.get("started_at") or not state.get("ended_at"):
        return None
    start = dt.datetime.fromisoformat(state["started_at"])
    end = dt.datetime.fromisoformat(state["ended_at"])
    seconds = (end - start).total_seconds()
    require(seconds >= 0, "A job ended before it started")
    return seconds


def common_game_bootstrap(per_pair_deltas: np.ndarray) -> dict:
    # Resample one common game column for all three model pairs together. This
    # retains their dependence and never treats the 9,000 outcomes as iid games.
    per_game = per_pair_deltas.mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAPS)
    for start in range(0, BOOTSTRAPS, 100):
        count = min(100, BOOTSTRAPS - start)
        indices = rng.integers(0, len(per_game), size=(count, len(per_game)))
        draws[start:start + count] = per_game[indices].mean(axis=1)
    return {
        "mean_delta_win_rate": float(per_game.mean()),
        "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
        "replicates": BOOTSTRAPS,
        "rng_seed": BOOTSTRAP_SEED,
        "sampling_unit": "one common holdout game seed, shared across all three model pairs",
        "independent_game_seeds": len(per_game),
        "conditions_on_trained_model_pairs": len(per_pair_deltas),
        "includes_training_seed_population_uncertainty": False,
    }


def summarize(pilot: Path) -> dict:
    pilot = pilot.resolve()
    ledger_path = pilot / "ledger.json"
    ledger = read_json(ledger_path)
    require(ledger.get("status") == "complete", "Pilot has not completed; no holdout files will be read")
    plan = ledger["plan"]
    jobs = plan["jobs"]
    states = ledger["jobs"]
    ids = [job["id"] for job in jobs]
    require(len(ids) == len(set(ids)) == 13 and set(ids) == set(states),
            "Expected exactly 13 distinct jobs in both the plan and ledger")
    require(all(state.get("status") == "complete" for state in states.values()),
            "All 13 jobs must be complete before analysis")
    trains = [job for job in jobs if job["kind"] == "train"]
    evaluations = [job for job in jobs if job["kind"] == "eval"]
    seeds = plan["train_seeds"]
    require(len(seeds) == len(set(seeds)) == 3, "Expected three distinct training seeds")
    require(len(trains) == 6 and len(evaluations) == 7 and jobs[:6] == trains,
            "Expected six training jobs followed by seven evaluations")
    require({(job["seed"], job["mode"]) for job in trains}
            == {(seed, mode) for seed in seeds for mode in ("fresh", "failure-replay")},
            "Training jobs must contain one fresh/replay pair per seed")
    require({job["model_id"] for job in evaluations} == {"base", *[job["id"] for job in trains]},
            "Each endpoint and the base must have exactly one evaluation")
    budget = plan["budget"]
    require(budget["effective_per_run"] == STEPS_PER_RUN
            and budget["total_effective_transitions"] == 6 * STEPS_PER_RUN
            and budget["train_runs"] == 6, "Training budget differs from the registered six-run pilot")
    require(plan["holdout"]["episodes"] == EPISODES and plan["replay_p"] == 0.25,
            "Expected the registered 3,000-game holdout and 25% replay")
    runner, stats = load_helpers(plan)
    require(runner["plan_sha"](plan) == ledger["plan_sha256"], "Ledger plan fingerprint differs")
    file_sha = runner["file_sha"]
    panel = stats["_make_eval_seeds"](plan["holdout"]["seed"], EPISODES)
    require(len(set(panel)) == EPISODES
            and runner["canonical_sha"](panel) == plan["holdout"]["seed_panel_sha256"],
            "Recorded holdout seed panel differs from the exact evaluation generator")
    remote_root = plan["out"]
    endpoint_data = {}
    common_args = None
    local_checkpoints = 0
    for job in trains:
        state = states[job["id"]]
        recorded = str(PurePosixPath(job["out"]) / "endpoint_metadata.json")
        path = relocate(recorded, remote_root, pilot)
        verify_artifact(path, artifact_for(state, recorded), file_sha)
        endpoint = read_json(path)
        require(endpoint["num_timesteps"] == STEPS_PER_RUN
                and endpoint.get("finite_model_optimizer_reward_norm") is True,
                f"Invalid step count or finite-state validation: {job['id']}")
        require(endpoint["engine_version"] == plan["runtime"]["engine_version"]
                and endpoint["layout"] == plan["runtime"]["layout"]
                and endpoint["reward_sha256"] == plan["base_checkpoint"]["reward_sha256"],
                f"Endpoint engine, layout, or reward differs: {job['id']}")
        args = endpoint["args"]
        require(args.get("seed") == args.get("torch_seed") == job["seed"]
                and args.get("start_mode") == job["mode"]
                and args.get("timesteps") == STEPS_PER_RUN
                and args.get("resume") is None
                and args.get("init_weights") == plan["base_checkpoint"]["path"],
                f"Endpoint seed, initialization, or budget differs: {job['id']}")
        shared = {key: value for key, value in args.items()
                  if key not in {"seed", "torch_seed", "out", "start_mode", "failure_seeds_file"}}
        require(common_args is None or shared == common_args, "Training arms have unmatched common arguments")
        common_args = shared
        checkpoint_artifact = artifact_for(state, job["checkpoint"])
        require(endpoint["path"] == job["checkpoint"]
                and endpoint["sha256"] == checkpoint_artifact["sha256"]
                and endpoint["size"] == checkpoint_artifact["size"],
                f"Checkpoint metadata differs from ledger: {job['id']}")
        checkpoint_path = relocate(job["checkpoint"], remote_root, pilot)
        have_checkpoint = checkpoint_path.exists()
        if have_checkpoint:
            verify_artifact(checkpoint_path, checkpoint_artifact, file_sha)
            local_checkpoints += 1
        curriculum = endpoint.get("training_curriculum")
        replayed = 0
        if job["mode"] == "failure-replay":
            require(isinstance(curriculum, dict), "Replay endpoint lacks curriculum metadata")
            for key, expected in {
                "mode": "failure-replay", "replay_p": 0.25, "starts_at": "ante_1",
                "seed_pool_sha256": plan["failure_manifest"]["seed_pool_sha256"],
                "file_sha256": plan["failure_manifest"]["file_sha256"],
                "seed_count": plan["failure_manifest"]["seed_count"],
            }.items():
                require(curriculum.get(key) == expected, f"Replay metadata differs: {job['id']} / {key}")
            replayed = curriculum.get("replayed_resets_this_process")
            require(type(replayed) is int and replayed > 0, "Replay endpoint recorded no replayed resets")
        else:
            require(curriculum is None, "Fresh endpoint unexpectedly contains replay metadata")
        endpoint_data[job["id"]] = {
            "checkpoint_sha256": endpoint["sha256"], "checkpoint_bytes_verified_locally": have_checkpoint,
            "training_steps": endpoint["num_timesteps"], "replayed_resets": replayed,
            "training_elapsed_seconds": elapsed(state),
        }
    # Check ordering from recorded wall times when interruption recovery retained
    # them. Missing end times remain unknown, not invented durations.
    training_ends = [states[job["id"]].get("ended_at") for job in trains]
    eval_starts = [states[job["id"]].get("started_at") for job in evaluations]
    timing_verified = all(training_ends) and all(eval_starts)
    if timing_verified:
        require(max(dt.datetime.fromisoformat(x) for x in training_ends)
                <= min(dt.datetime.fromisoformat(x) for x in eval_starts),
                "Holdout evaluation began before all training ended")
    evaluated = {}
    episode_rows = {}
    for job in evaluations:
        state = states[job["id"]]
        output = relocate(job["out"], remote_root, pilot)
        for name in ("summary.json", "per_episode.json"):
            recorded = str(PurePosixPath(job["out"]) / name)
            verify_artifact(output / name, artifact_for(state, recorded), file_sha)
        # Reuse the producer's exact schema/seed/finite-result validation with a
        # relocated output directory. This does not load a checkpoint or model.
        summary = runner["validate_evaluation"]({**job, "out": str(output)}, plan)
        rows = read_json(output / "per_episode.json")["episodes"]
        require([row["seed"] for row in rows] == panel, "Holdout order/IDs differ across models")
        wins = sum(row["win"] for row in rows)
        rate_ci = list(stats["wilson"](wins, EPISODES))
        require(np.allclose(summary["fast"]["win_rate_ci95"], rate_ci, rtol=0, atol=1e-12),
                "Saved Wilson interval disagrees with holdout wins")
        model_id = job["model_id"]
        evaluated[model_id] = {
            **endpoint_data.get(model_id, {"checkpoint_sha256": plan["base_checkpoint"]["sha256"]}),
            "holdout_wins": wins, "holdout_episodes": EPISODES, "win_rate": wins / EPISODES,
            "win_rate_ci95": rate_ci, "mean_ante": float(np.mean([row["ante"] for row in rows])),
            "evaluation_elapsed_seconds": elapsed(state),
        }
        episode_rows[model_id] = rows
    pairs = []
    delta_rows = []
    for seed in seeds:
        ids_by_mode = {job["mode"]: job["id"] for job in trains if job["seed"] == seed}
        fresh_id, replay_id = ids_by_mode["fresh"], ids_by_mode["failure-replay"]
        fresh, replay = episode_rows[fresh_id], episode_rows[replay_id]
        paired = stats["crn_paired_compare"](replay, fresh, n_boot=BOOTSTRAPS, seed=BOOTSTRAP_SEED)
        # The reused function calls its comparator "base"; in this primary
        # comparison that comparator is the matched fresh continuation.
        paired["mcnemar_fresh_only_wins"] = paired.pop("mcnemar_base_only_wins")
        paired["mcnemar_replay_only_wins"] = paired.pop("mcnemar_new_only_wins")
        pairs.append({"training_seed": seed, "fresh": evaluated[fresh_id],
                      "failure_replay": evaluated[replay_id], "replay_minus_fresh": paired})
        fresh_by_seed = {row["seed"]: row for row in fresh}
        replay_by_seed = {row["seed"]: row for row in replay}
        delta_rows.append([int(replay_by_seed[s]["win"]) - int(fresh_by_seed[s]["win"])
                           for s in sorted(panel)])
    deltas = [pair["replay_minus_fresh"]["delta_win_rate"] for pair in pairs]
    aggregate_bootstrap = common_game_bootstrap(np.asarray(delta_rows, dtype=float))
    require(math.isclose(float(np.mean(deltas)), aggregate_bootstrap["mean_delta_win_rate"], abs_tol=1e-12),
            "Aggregate and per-pair effects disagree")
    train_times = [elapsed(states[job["id"]]) for job in trains]
    eval_times = [elapsed(states[job["id"]]) for job in evaluations]
    return {
        "schema_version": 1,
        "provenance": {
            "ledger_sha256": file_sha(ledger_path), "plan_sha256": ledger["plan_sha256"],
            "summarizer_sha256": file_sha(Path(__file__)),
            "evaluation_source_sha256": plan["runtime"]["source_files"]["scripts/eval_compare.py"],
            "numpy_version": np.__version__, "engine_version": plan["runtime"]["engine_version"],
        },
        "validation": {
            "complete_jobs": 13, "training_runs": 6, "evaluated_models": 7,
            "json_artifact_hashes_verified": True, "exact_seed_ids_and_order_verified": True,
            "checkpoint_hashes_match_ledger": True, "local_checkpoint_bytes_verified": local_checkpoints,
            "training_before_holdout_verified_from_timestamps": bool(timing_verified),
        },
        "training_budget": {"steps_per_run": STEPS_PER_RUN, "total_steps": 6 * STEPS_PER_RUN},
        "holdout": {**plan["holdout"], "independent_game_seeds": EPISODES,
                    "trained_model_pairs": 3, "shared_across_all_models": True},
        "base": evaluated["base"], "pairs": pairs,
        "aggregate": {
            "mean_fresh_win_rate": float(np.mean([pair["fresh"]["win_rate"] for pair in pairs])),
            "mean_replay_win_rate": float(np.mean([pair["failure_replay"]["win_rate"] for pair in pairs])),
            "mean_replay_minus_fresh": float(np.mean(deltas)),
            "pair_delta_range": [min(deltas), max(deltas)],
            "positive_pairs": sum(value > 0 for value in deltas),
            "common_game_bootstrap": aggregate_bootstrap,
        },
        "elapsed_seconds": {
            "training_jobs_sum": sum(train_times) if all(x is not None for x in train_times) else None,
            "evaluation_jobs_sum": sum(eval_times) if all(x is not None for x in eval_times) else None,
        },
        "interpretation": {
            "primary_comparison": "matched failure-replay minus fresh continuation, averaged over three training seeds",
            "rate_units": "fractions; multiply differences by 100 for percentage points",
            "bootstrap_scope": "game-sampling uncertainty conditional on these three fixed trained model pairs",
            "not_estimated": "uncertainty over the population of training seeds; three seeds remain a pilot",
            "no_pseudoreplication": "the same 3,000 games are shared; this is not 9,000 independent games",
            "base_comparison_caveat": "both training arms include continuation and the common GAE boundary fix",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=Path, required=True, help="Downloaded pilot root containing ledger.json")
    parser.add_argument("--out", type=Path, help="Optional output JSON; JSON is also printed to stdout")
    args = parser.parse_args()
    result = summarize(args.pilot)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        require(args.out.resolve() != (args.pilot / "ledger.json").resolve(), "Output must not overwrite ledger.json")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"Pilot summary stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
