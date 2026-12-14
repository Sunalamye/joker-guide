"""Seed identity and pairing are part of the evaluation contract."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/eval_compare.py"
_spec = importlib.util.spec_from_file_location("eval_protocol", _path)
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def row(seed, win=True, ante=8):
    return {"seed": seed, "win": win, "ante": ante}


def test_uint64_seed_strings_roundtrip_and_pair_by_identity():
    # Adjacent IDs above 2**53 must remain distinct through JSON-facing tools.
    ids = [2**63 + 1, 2**63 + 2]
    base = [row(str(ids[0]), False, 3), row(str(ids[1]), True, 8)]
    new = [row(ids[1], False, 4), row(ids[0], True, 8)]
    result = evaluation.crn_paired_compare(new, base, n_boot=40)
    assert result["n_paired"] == 2 and result["delta_win_rate"] == 0
    assert result["delta_mean_ante"] == 0.5
    assert result["mcnemar_base_only_wins"] == result["mcnemar_new_only_wins"] == 1
    assert result["panel_sha256"] == evaluation._panel_hash(ids[::-1])


@pytest.mark.parametrize(
    "bad",
    [
        [row("9"), row("9")],
        [{"win": True, "ante": 8}],
        [row(9007199254740993.0)],
        [row(True)],
        [row("01")],
        [row("-1")],
        [row(str(2**64))],
        [row("9", ante=float("nan"))],
        [row("9", win="false")],
    ],
)
def test_ambiguous_or_invalid_rows_are_rejected(bad):
    with pytest.raises(ValueError):
        evaluation.crn_paired_compare(bad, [row("9")], n_boot=10)


def test_missing_or_extra_panel_entries_are_not_silently_dropped():
    with pytest.raises(ValueError, match="same seed panel"):
        evaluation.crn_paired_compare([row("1"), row("2")], [row("1")])
    with pytest.raises(ValueError, match="same seed panel"):
        evaluation.crn_paired_compare([row("1")], [row("2")])


def test_seed_generation_is_deterministic_and_unique():
    result = evaluation._make_eval_seeds(123, 200)
    assert result == evaluation._make_eval_seeds(123, 200)
    assert len(result) == len(set(result)) == 200
    assert all(0 < value < 2**62 for value in result)


def test_exact_collection_records_only_first_completion_and_strings():
    class Env:
        n = 2

        def reset(self, seeds):
            self.seeds, self.steps = seeds, 0
            return np.zeros((2, 1)), np.ones((2, 1))

        def step(self, actions):
            self.steps += 1
            finished = (
                [{"env": 1, "ante": 8, "win": True, "ret": 1, "len": 1}]
                if self.steps == 1
                else [
                    {"env": 0, "ante": 4, "win": False, "ret": 0, "len": 2},
                    {"env": 1, "ante": 2, "win": False, "ret": 0, "len": 1},
                ]
            )
            return np.zeros((2, 1)), np.ones((2, 1)), None, None, None, finished, None

    ids = [str(2**63 + 11), str(2**63 + 12), str(2**63 + 13)]
    result = evaluation._collect_exact_seeded_episodes(Env(), lambda _o, _m: None, ids)
    assert [r["seed"] for r in result] == ids
    assert [r["win"] for r in result] == [False, True, False]


def test_cli_uses_loaded_checkpoint_snapshot_and_writes_protocol(
    tmp_path, monkeypatch, capsys
):
    import hashlib
    import json
    import sys
    import torch
    from joker_env.fast_ppo import ActorCritic, layout_fingerprint

    checkpoint = tmp_path / "latest.pt"
    args = {"net_arch": [8], "compact_obs": True}
    torch.save(
        {
            "args": args,
            "layout": layout_fingerprint(),
            "model": ActorCritic.from_checkpoint_args(args, True).state_dict(),
        },
        checkpoint,
    )
    original_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    def fake_run(*_args, **_kwargs):
        # Simulate the producer atomically publishing a newer latest checkpoint.
        checkpoint.write_bytes(b"newer checkpoint, not evaluated")
        return {"win_rate": 1.0}, [row(str(2**63 + 1))]

    monkeypatch.setattr(evaluation, "run", fake_run)
    output = tmp_path / "episodes.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_compare.py",
            "--fast",
            str(checkpoint),
            "--save-per-ep",
            str(output),
            "--deterministic",
        ],
    )
    evaluation.main()
    data = json.loads(output.read_text())
    assert data["checkpoint_sha256"] == original_hash
    assert data["protocol"]["deterministic"] is True
    assert data["protocol"]["inference_precision"] == "fp32"
    assert data["episodes"][0]["seed"] == str(2**63 + 1)
    assert json.loads(capsys.readouterr().out)["fast"]["win_rate"] == 1.0
