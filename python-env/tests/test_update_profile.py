"""Real-data profiling must never disguise fabricated targets or skipped updates."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def profile():
    source = Path(__file__).resolve().parents[2] / "scripts" / "update_profile.py"
    spec = importlib.util.spec_from_file_location("joker_update_profile", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def observation_bank(profile):
    return {
        "obs": np.ones((2, 608), dtype=np.float32),
        "mask": np.ones((2, profile.ACTION_MASK_SIZE), dtype=bool),
    }


def test_defaults_have_five_windows_and_no_synthetic_data_option(profile):
    args = profile.parser().parse_args([])
    assert args.windows == 5
    assert not args.forward_only
    help_text = profile.parser().format_help()
    assert "--checkpoint" in help_text
    assert "--observations" in help_text
    assert "--encoder-amp" in help_text
    assert "--pointer-head" in help_text
    assert "--synthetic" not in help_text


def test_observation_only_bank_cannot_create_ppo_targets(profile, observation_bank):
    validated = profile.validate_bank(observation_bank, 608, require_targets=False)
    assert "adv" not in validated
    with pytest.raises(ValueError, match="forward-only"):
        profile.validate_bank(observation_bank, 608, require_targets=True)


@pytest.mark.parametrize(
    "damage", ["nonfinite", "wrong_width", "nonbinary_mask", "no_action"]
)
def test_invalid_observations_rejected(profile, observation_bank, damage):
    if damage == "nonfinite":
        observation_bank["obs"][0, 0] = np.nan
    elif damage == "wrong_width":
        observation_bank["obs"] = observation_bank["obs"][:, :-1]
    elif damage == "nonbinary_mask":
        observation_bank["mask"] = observation_bank["mask"].astype(np.float32)
        observation_bank["mask"][0, 0] = 0.5
    else:
        observation_bank["mask"][0, : profile.ACTION_PARAM_SIZES[0]] = False
    with pytest.raises(ValueError):
        profile.validate_bank(observation_bank, 608, require_targets=False)


def test_action_and_target_validation(profile, observation_bank):
    bank = dict(
        observation_bank,
        act=np.zeros((2, profile.N_HEADS), dtype=np.int64),
        logp=np.zeros(2),
        adv=np.ones(2),
        ret=np.ones(2),
        val=np.zeros(2),
    )
    assert profile.validate_bank(bank, 608, True)["act"].dtype == np.int64
    bank["act"][0, 0] = profile.ACTION_PARAM_SIZES[0]
    with pytest.raises(ValueError, match="out-of-range"):
        profile.validate_bank(bank, 608, True)
    bank["act"][0, 0] = 0
    bank["ret"][0] = np.inf
    with pytest.raises(ValueError, match="ret must be"):
        profile.validate_bank(bank, 608, True)


def test_real_rollout_updates_optimizer_and_roundtrips_bank(profile, tmp_path, capsys):
    pytest.importorskip("joker_core")
    bank_path = tmp_path / "native_rollout.npz"
    output_path = tmp_path / "profile.json"
    common = [
        "--device",
        "cpu",
        "--threads",
        "1",
        "--net-arch",
        "8",
        "--batch-size",
        "4",
        "--windows",
        "2",
        "--iterations",
        "1",
        "--warmup",
        "1",
        "--profile-steps",
        "0",
    ]
    code = profile.main(
        common
        + [
            "--n-envs",
            "2",
            "--n-steps",
            "4",
            "--save-bank",
            str(bank_path),
            "--output",
            str(output_path),
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(output_path.read_text()) == report
    assert report["scope"] == "fixed_minibatch_compute"
    assert report["end_to_end_training_sps"] is None
    assert report["data_provenance"]["kind"] == "native_rollout"
    assert report["data_provenance"]["native_transitions"] >= 8
    assert report["bank_rows"] == 8
    assert report["all_parameters_finite"]
    assert report["optimizer_steps_match_completed"]
    assert report["update_counts_including_warmup_and_profiler"] == {
        "attempted": 3,
        "completed": 3,
        "skipped_nonfinite": 0,
        "skipped_kl": 0,
        "optimizer_step_calls": 3,
    }
    with np.load(bank_path, allow_pickle=False) as bank:
        assert bank["obs"].shape == (8, 608)
        assert bank["obs"].dtype == np.float32
        assert bank["mask"].shape == (8, 78)
        assert bank["mask"].dtype == bool
        assert not np.all(bank["obs"] == 0)
        assert np.isfinite(bank["adv"]).all()
    args = profile.parser().parse_args(common + ["--observations", str(bank_path)])
    loaded = profile.run(args)
    assert loaded["success"]
    assert loaded["data_provenance"]["kind"] == "external_npz"
    assert loaded["data_provenance"]["provenance_verified"] is False
    assert loaded["data_provenance"]["supplied_metadata"]["kind"] == "native_rollout"


def test_optimizer_is_not_only_a_forward_backward_benchmark(profile):
    pytest.importorskip("joker_core")
    args = profile.parser().parse_args(
        [
            "--device",
            "cpu",
            "--net-arch",
            "8",
            "--n-envs",
            "2",
            "--n-steps",
            "4",
            "--batch-size",
            "4",
        ]
    )
    torch.set_num_threads(1)
    torch.manual_seed(7)
    device = torch.device("cpu")
    model, params, _ = profile.build_model(args, device)
    bank, _ = profile.collect_bank(model, params, args, device)
    bank = profile.validate_bank(bank, model.obs_dim, True)
    bufs = tuple(torch.as_tensor(bank[key][:4]) for key in profile.PPO_FIELDS)
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    update, counts = profile.make_updater(model, bufs, args, params, device)
    assert update() == "ok"
    assert counts["optimizer_step_calls"] == 1
    assert any(
        not torch.equal(before[name], parameter)
        for name, parameter in model.named_parameters()
    )


def test_cpu_graph_mode_is_rejected(profile):
    args = profile.parser().parse_args(["--device", "cpu", "--mode", "graph"])
    with pytest.raises(ValueError, match="CUDA Graph"):
        profile.run(args)


def test_nonfinite_update_is_counted_as_skipped(profile):
    pytest.importorskip("joker_core")
    args = profile.parser().parse_args(
        [
            "--device",
            "cpu",
            "--net-arch",
            "8",
            "--n-envs",
            "2",
            "--n-steps",
            "4",
            "--batch-size",
            "4",
        ]
    )
    device = torch.device("cpu")
    model, params, _ = profile.build_model(args, device)
    bank, _ = profile.collect_bank(model, params, args, device)
    bufs = tuple(torch.as_tensor(bank[key][:4]) for key in profile.PPO_FIELDS)
    bufs[4].fill_(float("nan"))  # Simulate a numerical failure after input validation.
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    update, counts = profile.make_updater(model, bufs, args, params, device)
    assert update() == "skip"
    assert counts["skip"] == 1
    assert counts["optimizer_step_calls"] == 0
    assert all(
        torch.equal(before[name], parameter)
        for name, parameter in model.named_parameters()
    )


def test_checkpoint_architecture_and_weights_are_really_loaded(profile, tmp_path):
    params = {
        "net_arch": [8],
        "compact_obs": True,
        "shared_trunk": True,
        "aux_score_coef": 0.1,
        "aux_blind_coef": 0.1,
    }
    original = profile.ActorCritic.from_checkpoint_args(params, compact=True)
    path = tmp_path / "policy.pt"
    torch.save(
        {
            "args": params,
            "model": original.state_dict(),
            "engine_version": profile.engine_version(),
        },
        path,
    )
    args = profile.parser().parse_args(["--device", "cpu", "--checkpoint", str(path)])
    loaded, actual, inactive = profile.build_model(args, torch.device("cpu"))
    assert actual["net_arch"] == [8]
    assert actual["shared_trunk"] is True
    assert any(name.startswith("score_head.") for name in inactive)
    assert any(name.startswith("blind_head.") for name in inactive)
    for name, value in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)
