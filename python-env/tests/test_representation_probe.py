"""Offline probe metrics and isolation from a live policy's training state."""

import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from joker_env.fast_ppo import ActorCritic, layout_fingerprint
from joker_env.obs_layout import COMPACT_OFFSETS
from joker_env.obs_schema import COMPACT_SIZE

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "jg_representation_probe", ROOT / "scripts/representation_probe.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def bank(n=8):
    obs = np.zeros((n, COMPACT_SIZE), dtype=np.float32)
    obs[:, 0] = np.linspace(0, 1, n)
    obs[:, 1] = np.arange(n) % 3 / 8 + 0.125
    obs[:, 3] = np.arange(n) % 4 / 4
    obs[:, COMPACT_OFFSETS["hand0.rank"][0]] = 1 + np.arange(n) % 13
    obs[:, COMPACT_OFFSETS["hand0.suit"][0]] = 1
    obs[::2, COMPACT_OFFSETS["joker0.id"][0]] = 1
    return obs


def test_rank_zero_rank_ceiling_and_zero_activity():
    zero = probe.activation_statistics(torch.zeros(4, 3))
    assert zero["effective_rank"] == 0 and zero["numerical_rank"] == 0
    assert zero["dormant_fraction"] == 1 and zero["rank_ceiling"] == 3
    constant = probe.activation_statistics(torch.ones(4, 3))
    assert constant["effective_rank"] == 0 and constant["dormant_fraction"] == 0
    eye = probe.activation_statistics(torch.eye(4))
    assert eye["effective_rank"] == pytest.approx(3)
    assert eye["numerical_rank"] == 3
    assert eye["effective_rank_fraction"] == pytest.approx(1)


def test_rank_uses_singular_values_not_covariance_eigenvalues():
    x = torch.tensor([[3.0, 0], [-3.0, 0], [0, 1.0], [0, -1.0]])
    got = probe.activation_statistics(x)
    expected = np.exp(-0.75 * np.log(0.75) - 0.25 * np.log(0.25))
    assert got["effective_rank"] == pytest.approx(expected)


def test_dormancy_uses_absolute_activation_and_empty_groups_are_explicit():
    values = torch.tensor([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]])
    assert probe.activation_statistics(values)["dormant_fraction"] == pytest.approx(
        1 / 3
    )
    empty = probe.activation_statistics(torch.empty(0, 8))
    assert empty["status"] == "no_samples" and empty["effective_rank"] is None
    with pytest.raises(ValueError, match="non-finite activation"):
        probe.activation_statistics(torch.tensor([[float("nan"), 1.0]]))


def test_stratified_selection_is_deterministic_and_covers_rare_groups():
    strata = {"stage": np.array([0] * 9 + [1] + [2] * 2)}
    got = probe.stratified_indices(12, 5, strata)
    assert got.tolist() == [0, 9, 10, 1, 11]
    np.testing.assert_array_equal(probe.stratified_indices(12, 5, strata), got)
    with pytest.raises(ValueError, match="one entry"):
        probe.stratified_indices(12, 5, {"stage": np.array([1])})


@pytest.mark.parametrize("encoder", ["mlp", "deep_sets", "attention"])
def test_probe_preserves_parameters_gradients_modes_and_rng(encoder):
    torch.manual_seed(5)
    np.random.seed(5)
    random.seed(5)
    model = ActorCritic(
        [8],
        compact=True,
        deep_sets=encoder == "deep_sets",
        entity_attention=encoder == "attention",
        entity_mask=encoder == "attention",
    ).train()
    model.vf_net.eval()  # 混合module mode也不可被probe改掉。
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    before_parameters = {k: v.detach().clone() for k, v in model.state_dict().items()}
    before_gradients = [p.grad.detach().clone() for p in model.parameters()]
    before_modes = [m.training for m in model.modules()]
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    random_state = random.getstate()
    obs = bank()
    report = probe.probe_model(
        model, obs, batch_size=3, strata={"stage": obs[:, 3]}, stratum_min_samples=2
    )
    assert report["observation_count"] == 8
    assert "policy.hidden" in report["layers"] and "value.hidden" in report["layers"]
    assert not any("keep" in k or "padding" in k for k in report["layers"])
    if encoder == "attention":
        assert report["layers"]["encoder.joker.tokens.valid"]["sample_count"] == 4
        assert report["layers"]["encoder.joker.tokens.empty"]["sample_count"] == 60
    if encoder == "deep_sets":
        assert report["layers"]["encoder.joker.phi.valid"]["sample_count"] == 4
    for key, value in model.state_dict().items():
        assert torch.equal(value, before_parameters[key])
    for param, grad in zip(model.parameters(), before_gradients):
        assert torch.equal(param.grad, grad)
    assert [m.training for m in model.modules()] == before_modes
    assert torch.equal(torch.get_rng_state(), torch_state)
    after = np.random.get_state()
    assert after[0] == numpy_state[0] and after[2:] == numpy_state[2:]
    np.testing.assert_array_equal(after[1], numpy_state[1])
    assert random.getstate() == random_state


def test_probe_cli_hashes_fixed_bank_and_reports_selection(tmp_path):
    settings = {
        "net_arch": [8],
        "compact_obs": True,
        "entity_attention": True,
        "entity_mask": True,
    }
    model = ActorCritic.from_checkpoint_args(settings, compact=True)
    checkpoint = tmp_path / "policy.pt"
    observations = tmp_path / "bank.npz"
    output = tmp_path / "probe.json"
    torch.save(
        {"model": model.state_dict(), "args": settings, "layout": layout_fingerprint()},
        checkpoint,
    )
    np.savez(
        observations,
        obs=bank(12),
        deck=np.array(["red"] * 12),
        stake=np.array(["white"] * 12),
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/representation_probe.py"),
            "--checkpoint",
            str(checkpoint),
            "--observations",
            str(observations),
            "--output",
            str(output),
            "--max-samples",
            "8",
            "--batch-size",
            "3",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["observation_count"] == 8
    assert len(report["inputs"]["checkpoint_sha256"]) == 64
    assert len(report["inputs"]["observations_sha256"]) == 64
    assert len(set(report["inputs"]["selected_indices"])) == 8
    assert "stage" in report["stratum_counts"] and "ante" in report["stratum_counts"]
