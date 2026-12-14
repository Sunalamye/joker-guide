"""Bounded protocol planning and execution gates; these tests never train."""

import importlib.util
import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "jg_v011_experiments",
    os.environ.get(
        "JOKER_EXPERIMENT_SCRIPT", str(ROOT / "scripts/run_v011_experiments.py")
    ),
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def options(tmp_path, *extra):
    return runner.build_parser().parse_args(
        [
            "--out",
            str(tmp_path / "run"),
            "--purpose",
            "smoke",
            "--device",
            "cpu",
            "--variants",
            "B0",
            "--train-seeds",
            "7",
            "--steps",
            "128",
            "--n-envs",
            "8",
            "--n-steps",
            "8",
            "--batch-size",
            "32",
            "--net-arch",
            "8",
            "--eval-episodes",
            "4",
            "--eval-n-envs",
            "2",
            *extra,
        ]
    )


def manifest():
    return {
        "source_sha": "a" * 40,
        "source_hashes": {"python-env/src/joker_env/fast_ppo.py": "b" * 64},
        "production_hashes": {"python-env/src/joker_env/fast_ppo.py": "b" * 64},
        "native_extension_hashes": {"joker_core.abi3.so": "c" * 64},
        "production_dirty": False,
        "native_event_schema": 1,
        "python": "3.12",
        "torch": "test",
        "numpy": "test",
        "cuda": None,
        "gpu": None,
    }


def plan(tmp_path, *extra):
    return runner.build_plan(options(tmp_path, *extra), manifest=manifest())


def checkpoint(job, protocol, *, steps=None):
    return {
        "num_timesteps": (
            protocol["budget"]["steps_per_run"] if steps is None else steps
        ),
        "args": dict(job["expected_args"]),
        "model": {"weight": torch.ones(2)},
        "training_state": {
            "counters": {"ppo_updates_completed": 1},
            "native_transitions": 128,
        },
        "provenance": {
            name: protocol["manifest"][name]
            for name in ("source_sha", "source_hashes", "native_extension_hashes")
        },
        "reward_config": Path(protocol["reward"]["path"]).read_text(),
    }


def eval_payload(protocol, checkpoint_hash="e" * 64):
    panel = protocol["development_panel"]
    expected = protocol["evaluation_protocol"]
    return {
        "schema_version": 2,
        "seed": str(panel["base_seed"]),
        "n_envs": panel["n_envs"],
        "deck": expected["deck"],
        "stake": expected["stake"],
        "protocol": deepcopy(expected),
        "panel_sha256": panel["panel_sha256"],
        "checkpoint_sha256": checkpoint_hash,
        "episodes": [
            {"seed": seed, "win": False, "ante": 1, "ret": 0.0, "len": 2}
            for seed in panel["game_seeds"]
        ],
    }


def eval_summary(payload):
    return {
        "engine_version": payload["protocol"]["engine_version"],
        "fast": {
            "deck": payload["deck"],
            "stake": payload["stake"],
            "exact_crn": True,
            "episodes": len(payload["episodes"]),
            "win_rate": 0.0,
            "mean_ante": 1.0,
            "mean_return": 0.0,
            "mean_len": 2.0,
        },
    }


def test_matrix_separates_each_auxiliary_and_architecture_factor(tmp_path):
    protocol = plan(tmp_path, "--variants", *runner.VARIANTS)
    configs = {
        job["variant"]: {k: v for k, v in job["expected_args"].items() if k != "out"}
        for job in protocol["jobs"]
    }
    changed = lambda a, b: {
        key for key in configs[a] if configs[a][key] != configs[b][key]
    }
    assert changed("B1", "B0") == {"amp", "encoder_amp", "entity_direct"}
    assert changed("score", "B1") == {"aux_score_coef"}
    assert changed("blind", "B1") == {"aux_blind_coef"}
    assert changed("B2", "B1") == {"entity_mask"}
    assert changed("cross", "B2") == {"entity_cross"}
    assert changed("pointer", "B2") == {"pointer_head"}
    assert all(not cfg["entity_hand_pool"] for cfg in configs.values())
    assert len({job["directory"] for job in protocol["jobs"]}) == 7
    for job in protocol["jobs"]:
        assert "--init-weights" not in job["train_command"]
        assert "--resume" not in job["train_command"]
    assert "bundle" in runner.VARIANTS["B1"]["change"]


def test_generated_commands_match_real_trainer_parser_without_training(
    tmp_path, monkeypatch
):
    import argparse

    from joker_env import fast_ppo

    protocol = plan(tmp_path, "--variants", *runner.VARIANTS)
    original = argparse.ArgumentParser.parse_args

    class ParsedOnly(Exception):
        pass

    parsed = []

    def capture(parser, *args, **kwargs):
        parsed.append(original(parser, *args, **kwargs))
        raise ParsedOnly

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    for job in protocol["jobs"]:
        monkeypatch.setattr(sys, "argv", ["fast_ppo", *job["train_command"][3:]])
        with pytest.raises(ParsedOnly):
            fast_ppo.main()
        actual = vars(parsed[-1])
        assert {name: actual[name] for name in job["expected_args"]} == job[
            "expected_args"
        ]
    assert not (tmp_path / "run").exists()


def test_budget_accounts_for_rollout_rounding_before_any_run(tmp_path):
    protocol = plan(tmp_path, "--steps", "65")
    assert protocol["budget"]["steps_per_run"] == 128
    assert protocol["budget"]["training_steps_total"] == 128
    with pytest.raises(ValueError, match="exceeds cap"):
        plan(tmp_path, "--steps", "65", "--max-total-steps", "127")
    assert not (tmp_path / "run").exists()


def test_dependencies_seeds_and_unsupported_options_fail_at_planning(tmp_path):
    with pytest.raises(ValueError, match="direct comparison"):
        plan(tmp_path, "--variants", "cross")
    with pytest.raises(ValueError, match="unique"):
        plan(tmp_path, "--train-seeds", "7", "7")
    with pytest.raises(ValueError, match="at least 3"):
        plan(tmp_path, "--purpose", "screening")
    with pytest.raises(ValueError, match="batch_size must divide"):
        plan(tmp_path, "--batch-size", "17")
    with pytest.raises(ValueError, match="requires --cuda-graph"):
        plan(tmp_path, "--compile-update")


@pytest.mark.parametrize("value", [-1, 2**63, 7.0, True, "7"])
def test_training_seed_ranges_are_checked_before_any_training(tmp_path, value):
    args = options(tmp_path)
    args.train_seeds = [value]
    with pytest.raises(ValueError, match="training seeds.*int63"):
        runner.build_plan(args, manifest=manifest())
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("value", [-1, 2**64, 2**64 + 1, 7.0, True, "7"])
def test_development_seed_range_is_checked_before_training_not_after(tmp_path, value):
    args = options(tmp_path)
    args.development_seed = value
    with pytest.raises(ValueError, match="development seed.*uint64"):
        runner.build_plan(args, manifest=manifest())
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("training,development", [(0, 0), (2**63 - 1, 2**64 - 1)])
def test_boundary_seeds_remain_exact_through_commands(tmp_path, training, development):
    protocol = plan(
        tmp_path, "--train-seeds", str(training), "--development-seed", str(development)
    )
    command = protocol["jobs"][0]["train_command"]
    assert command[command.index("--seed") + 1] == str(training)
    evaluation = protocol["jobs"][0]["eval_command"]
    assert evaluation[evaluation.index("--seed") + 1] == str(development)
    with torch.random.fork_rng():
        torch.manual_seed(development)  # The later evaluation's accepted API range.


def test_new_development_panel_is_exact_and_rejects_known_overlap(tmp_path):
    protocol = plan(tmp_path)
    seeds = protocol["development_panel"]["game_seeds"]
    assert all(isinstance(seed, str) for seed in seeds)
    assert len(set(seeds)) == 4
    assert protocol["development_panel"]["role"] == "development_only"
    old = tmp_path / "old_holdout.json"
    old.write_text(json.dumps({"episodes": [{"seed": seeds[0]}]}))
    with pytest.raises(ValueError, match="overlaps"):
        plan(tmp_path, "--exclude-seeds", str(old))
    old.write_text(json.dumps([float(2**53 + 1)]))
    with pytest.raises(ValueError, match="never floats"):
        plan(tmp_path, "--exclude-seeds", str(old))


def test_evaluation_requires_full_ordered_panel_and_preserves_big_seeds(tmp_path):
    protocol = plan(tmp_path)
    p = tmp_path / "episodes.json"
    seeds = protocol["development_panel"]["game_seeds"]
    payload = eval_payload(protocol)
    for row in payload["episodes"]:
        row["seed"] = int(row["seed"])
    p.write_text(json.dumps(payload))
    endpoint = {"checkpoint_sha256": payload["checkpoint_sha256"]}
    runner.validate_eval_panel(p, protocol, endpoint)
    assert [row["seed"] for row in json.loads(p.read_text())["episodes"]] == seeds
    payload["episodes"] = payload["episodes"][:-1]
    p.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="ordered development"):
        runner.validate_eval_panel(p, protocol, endpoint)


def test_evaluation_rejects_completion_order_instead_of_frozen_seed_order(tmp_path):
    protocol = plan(tmp_path)
    payload = eval_payload(protocol)
    payload["episodes"].reverse()
    p = tmp_path / "episodes.json"
    p.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="ordered development"):
        runner.validate_eval_panel(p, protocol, {"checkpoint_sha256": "e" * 64})


def test_cpu_plan_protocol_matches_cuda_hidden_children_on_gpu_host(
    tmp_path, monkeypatch
):
    real = runner.evaluation_protocol

    def on_gpu(*args, **kwargs):
        return {**real(*args, **kwargs), "device": "cuda", "gpu": "test GPU"}

    monkeypatch.setattr(runner, "evaluation_protocol", on_gpu)
    protocol = plan(tmp_path)
    assert protocol["device_requested"] == "cpu"
    assert protocol["evaluation_protocol"]["device"] == "cpu"
    assert protocol["evaluation_protocol"]["gpu"] is None


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("schema_version", 999, "schema_version"),
        ("schema_version", 2.0, "schema_version"),
        ("protocol", {}, "protocol differs"),
        ("checkpoint_sha256", "f" * 64, "checkpoint hash"),
        ("panel_sha256", "0" * 64, "panel hash"),
        ("seed", "wrong", "sampling"),
        ("n_envs", 9, "sampling"),
        ("deck", "blue", "environment"),
        ("stake", "gold", "environment"),
    ],
)
def test_panel_gate_rejects_wrong_protocol_or_checkpoint_metadata(
    tmp_path, field, value, message
):
    protocol = plan(tmp_path)
    payload = eval_payload(protocol)
    endpoint = {"checkpoint_sha256": payload["checkpoint_sha256"]}
    payload[field] = value
    p = tmp_path / "episodes.json"
    before = json.dumps(payload)
    p.write_text(before)
    with pytest.raises(ValueError, match=message):
        runner.validate_eval_panel(p, protocol, endpoint)
    assert p.read_text() == before


def test_protocol_booleans_cannot_be_replaced_by_json_integers(tmp_path):
    protocol = plan(tmp_path)
    payload = eval_payload(protocol)
    payload["protocol"]["deterministic"] = 1
    p = tmp_path / "episodes.json"
    p.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="protocol differs"):
        runner.validate_eval_panel(p, protocol, {"checkpoint_sha256": "e" * 64})


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("win", "false", "boolean"),
        ("win", 1, "boolean"),
        ("ante", float("nan"), "ante.*finite"),
        ("ante", float("inf"), "ante.*finite"),
        ("ante", "not-a-number", "ante.*finite"),
        ("ante", True, "ante.*finite"),
        ("ret", float("nan"), "ret.*finite"),
        ("ret", "zero", "ret.*finite"),
        ("len", -1, "nonnegative integer"),
        ("len", 1.5, "nonnegative integer"),
    ],
)
def test_panel_gate_rejects_invalid_episode_outcomes(tmp_path, field, value, message):
    protocol = plan(tmp_path)
    payload = eval_payload(protocol)
    payload["episodes"][0][field] = value
    p = tmp_path / "episodes.json"
    before = json.dumps(payload)
    p.write_text(before)
    with pytest.raises(ValueError, match=message):
        runner.validate_eval_panel(p, protocol, {"checkpoint_sha256": "e" * 64})
    assert p.read_text() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("episodes", 1),
        ("exact_crn", False),
        ("win_rate", 1.0),
        ("mean_ante", 8.0),
        ("mean_return", float("nan")),
        ("mean_len", 10.0),
    ],
)
def test_summary_cannot_disagree_with_validated_per_game_outcomes(
    tmp_path, field, value
):
    payload = eval_payload(plan(tmp_path))
    summary = eval_summary(payload)
    runner.validate_eval_summary(summary, payload)
    summary["fast"][field] = value
    with pytest.raises(ValueError, match="summary"):
        runner.validate_eval_summary(summary, payload)


def test_endpoint_gate_requires_completed_finite_matching_training(tmp_path):
    protocol = plan(tmp_path)
    job = protocol["jobs"][0]
    p = tmp_path / "checkpoint.pt"
    ck = checkpoint(job, protocol)
    torch.save(ck, p)
    assert runner.verify_endpoint(p, job, protocol)["policy_decisions"] == 128
    for modify, message in [
        (lambda c: c.update(num_timesteps=64), "incomplete"),
        (lambda c: c["args"].update(aux_score_coef=1.0), "configuration differs"),
        (
            lambda c: c["training_state"]["counters"].update(ppo_updates_completed=0),
            "no completed",
        ),
        (
            lambda c: c["model"].update(weight=torch.tensor([float("nan")])),
            "non-finite",
        ),
        (
            lambda c: c["provenance"].update(source_sha="different"),
            "provenance differs",
        ),
        (lambda c: c.update(reward_config="{}"), "reward configuration"),
    ]:
        altered = deepcopy(ck)
        modify(altered)
        torch.save(altered, p)
        with pytest.raises(ValueError, match=message):
            runner.verify_endpoint(p, job, protocol)


def test_endpoint_hash_is_bound_to_loaded_bytes_even_if_path_is_replaced(
    tmp_path, monkeypatch
):
    protocol = plan(tmp_path)
    job = protocol["jobs"][0]
    path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint(job, protocol), path)
    original_hash = runner.digest(path.read_bytes())
    original_load = torch.load

    def replaced_after_load(*args, **kwargs):
        value = original_load(*args, **kwargs)
        path.write_bytes(b"concurrent replacement")
        return value

    monkeypatch.setattr(torch, "load", replaced_after_load)
    endpoint = runner.verify_endpoint(path, job, protocol)
    assert endpoint["checkpoint_sha256"] == original_hash
    assert endpoint["checkpoint_sha256"] != runner.digest(path.read_bytes())


def test_execution_rejects_dirty_source_and_existing_runs(tmp_path, monkeypatch):
    protocol = plan(tmp_path)
    protocol["manifest"]["production_dirty"] = True
    with pytest.raises(ValueError, match="commit production source"):
        runner.execute_plan(protocol)
    protocol["manifest"]["production_dirty"] = False
    Path(protocol["jobs"][0]["directory"]).mkdir(parents=True)
    with pytest.raises(ValueError, match="already exist"):
        runner.execute_plan(protocol)


def test_stale_plan_schema_is_rejected_before_training(tmp_path, monkeypatch):
    protocol = plan(tmp_path)
    protocol["schema_version"] = 1
    protocol.pop("evaluation_protocol")
    protocol["protocol_id"] = runner.canonical_hash(
        {key: value for key, value in protocol.items() if key != "protocol_id"}
    )
    monkeypatch.setattr(runner, "unchanged", lambda _: None)
    monkeypatch.setattr(
        runner,
        "run_process",
        lambda *a, **kw: pytest.fail("stale plan started a child"),
    )
    with pytest.raises(ValueError, match="stale protocol schema"):
        runner.execute_plan(protocol)
    assert not (tmp_path / "run").exists()


def test_mutated_plan_budget_cannot_keep_original_protocol_id(tmp_path, monkeypatch):
    protocol = plan(tmp_path)
    protocol["budget"]["steps_per_run"] += 64
    monkeypatch.setattr(runner, "unchanged", lambda _: None)
    monkeypatch.setattr(
        runner,
        "run_process",
        lambda *a, **kw: pytest.fail("mutated plan started a child"),
    )
    with pytest.raises(ValueError, match="plan integrity"):
        runner.execute_plan(protocol)
    assert not (tmp_path / "run").exists()


def test_incomplete_training_is_not_evaluated(tmp_path, monkeypatch):
    protocol = plan(tmp_path)
    job = protocol["jobs"][0]
    monkeypatch.setattr(runner, "unchanged", lambda _: None)
    calls = []

    def fake_process(command, log, device, deadline):
        calls.append(command)
        path = Path(job["checkpoint"])
        path.parent.mkdir(parents=True)
        torch.save(checkpoint(job, protocol, steps=64), path)

    monkeypatch.setattr(runner, "run_process", fake_process)
    with pytest.raises(ValueError, match="incomplete"):
        runner.execute_plan(protocol)
    assert len(calls) == 1 and "joker_env.fast_ppo" in calls[0]
    ledger = json.loads((tmp_path / "run/ledger.json").read_text())
    assert ledger["status"] == "stopped" and ledger["completed_jobs"] == []
    assert not Path(job["episodes"]).exists()


def test_verified_endpoint_then_eval_creates_development_ledger(tmp_path, monkeypatch):
    protocol = plan(tmp_path)
    job = protocol["jobs"][0]
    monkeypatch.setattr(runner, "unchanged", lambda _: None)
    calls = []

    def fake_process(command, log, device, deadline):
        calls.append(command)
        if "joker_env.fast_ppo" in command:
            path = Path(job["checkpoint"])
            path.parent.mkdir(parents=True)
            torch.save(checkpoint(job, protocol), path)
        else:
            payload = eval_payload(
                protocol, runner.digest(Path(job["checkpoint"]).read_bytes())
            )
            Path(job["episodes"]).write_text(json.dumps(payload))
            log.write_text(json.dumps(eval_summary(payload)))

    monkeypatch.setattr(runner, "run_process", fake_process)
    result = runner.execute_plan(protocol)
    assert len(calls) == 2
    assert result["status"] == "completed_development_screen"
    assert len(result["completed_jobs"]) == 1
    assert "champion" not in result
    record = result["completed_jobs"][0]
    assert record["development_payload_sha256"] == runner.digest(
        Path(job["episodes"]).read_bytes()
    )


def test_source_change_during_last_evaluation_is_not_marked_completed(
    tmp_path, monkeypatch
):
    protocol = plan(tmp_path)
    job = protocol["jobs"][0]
    checks = []

    def unchanged(_plan):
        checks.append(None)
        if len(checks) == 4:  # Before execute, before train, after train, after eval.
            raise ValueError("frozen execution environment changed during evaluation")

    def fake_process(command, log, device, deadline):
        if "joker_env.fast_ppo" in command:
            path = Path(job["checkpoint"])
            path.parent.mkdir(parents=True)
            torch.save(checkpoint(job, protocol), path)
        else:
            payload = eval_payload(
                protocol, runner.digest(Path(job["checkpoint"]).read_bytes())
            )
            Path(job["episodes"]).write_text(json.dumps(payload))
            log.write_text(json.dumps(eval_summary(payload)))

    monkeypatch.setattr(runner, "unchanged", unchanged)
    monkeypatch.setattr(runner, "run_process", fake_process)
    with pytest.raises(ValueError, match="changed during evaluation"):
        runner.execute_plan(protocol)
    ledger = json.loads((tmp_path / "run/ledger.json").read_text())
    assert ledger["status"] == "stopped" and ledger["completed_jobs"] == []


def test_source_drift_and_time_cap_stop_before_child_process(tmp_path, monkeypatch):
    protocol = plan(tmp_path)
    changed = deepcopy(protocol["manifest"])
    changed["source_sha"] = "changed"
    monkeypatch.setattr(runner, "runtime_manifest", lambda: changed)
    with pytest.raises(ValueError, match="environment changed"):
        runner.unchanged(protocol)
    with pytest.raises(TimeoutError, match="budget exhausted"):
        runner.run_process(
            [sys.executable, "-c", "raise RuntimeError('must not run')"],
            tmp_path / "log",
            "cpu",
            time.monotonic() - 1,
        )
    assert not (tmp_path / "log").exists()


def test_successful_evaluation_json_is_not_corrupted_by_stderr_warning(tmp_path):
    output = tmp_path / "eval.json"
    command = [
        sys.executable,
        "-c",
        "import sys; print('{\"status\": \"passed\"}'); print('harmless runtime warning', file=sys.stderr)",
    ]
    runner.run_process(command, output, "cpu", time.monotonic() + 30)
    assert json.loads(output.read_text()) == {"status": "passed"}
    assert "harmless runtime warning" in output.with_suffix(".stderr.log").read_text()


def test_cli_defaults_to_plan_without_starting_training(tmp_path):
    out = tmp_path / "dry"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_v011_experiments.py"),
            "--out",
            str(out),
            "--purpose",
            "smoke",
            "--device",
            "cpu",
            "--variants",
            "B0",
            "--train-seeds",
            "7",
            "--steps",
            "128",
            "--n-envs",
            "8",
            "--n-steps",
            "8",
            "--batch-size",
            "32",
            "--eval-episodes",
            "4",
            "--net-arch",
            "8",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "dry_run_no_training"
    protocol = json.loads((out / "protocol_plan.json").read_text())
    assert protocol["manifest"]["production_hashes"]
    assert not (out / "protocol.json").exists()
    assert not (out / "ledger.json").exists()
    assert not any(Path(job["directory"]).exists() for job in protocol["jobs"])
