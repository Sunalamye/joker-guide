"""Exercise the production loss/update and resume paths, not auxiliary stand-ins."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from joker_env import fast_ppo as F
from joker_env import training_contract as TC
from joker_env.aux_training import JointAuxiliary

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "sil": ["--sil-coef", "0.1", "--sil-updates", "1", "--sil-buffer", "256"],
    "cem": ["--cem-coef", "0.1", "--cem-elite", "0.25"],
    "ppg": ["--ppg-aux-epochs", "1"],
    "critic_warmup": ["--critic-warmup-iters", "4"],
}


@pytest.fixture(scope="module", autouse=True)
def small_cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def resolved_native_rows():
    """One actual resolving Blind decision per env, with native score/outcome labels."""
    pytest.importorskip("joker_core")
    env = F.RustBatchEnv(4, seed=211, compact=True, collect_events=True)
    obs, mask = env.reset([7, 11, 13, 17])
    field = {name: index for index, name in enumerate(env.event_fields)}
    resolved = {}
    for _ in range(24):
        actions = np.zeros((4, F.N_HEADS), dtype=np.int64)
        priority = [17, 3, 4, 6, 14, 9] + list(range(19))
        actions[:, 0] = [
            next(action for action in priority if row[action]) for row in mask
        ]
        before_obs, before_mask = obs.copy(), mask.copy()
        obs, mask, _, _, _, _, _ = env.step(actions)
        for slot, event in enumerate(env.events):
            if (
                slot not in resolved
                and event[field["pre_stage"]] == 1
                and (event[field["blind_cleared"]] or event[field["terminated"]])
            ):
                resolved[slot] = (
                    before_obs[slot],
                    before_mask[slot],
                    actions[slot].copy(),
                    event.copy(),
                )
        if len(resolved) == 4:
            break
    assert len(resolved) == 4, "Real game fixture did not produce known Blind outcomes"
    return (
        *[
            np.stack([resolved[slot][column] for slot in range(4)])
            for column in range(4)
        ],
        env.event_fields,
    )


@pytest.mark.parametrize("head", ["score", "blind", "both"])
def test_production_ppo_loss_updates_auxiliary_encoder_with_primary_zero(
    head, resolved_native_rows
):
    torch.manual_seed(915)
    obs_np, mask_np, act_np, events, event_fields = resolved_native_rows
    model = F.ActorCritic(
        [16],
        compact=True,
        entity_attention=True,
        entity_mask=True,
        score_head=head in ("score", "both"),
        blind_head=head in ("blind", "both"),
    )
    obs, mask, act = torch.tensor(obs_np), torch.tensor(mask_np), torch.tensor(act_np)
    with torch.no_grad():
        dist, value = model(obs, mask)
        old_logp = dist.log_prob_heads(act).sum(-1)
    args = SimpleNamespace(
        n_steps=1,
        n_envs=4,
        batch_size=4,
        relevant_heads=False,
        normalize_advantage=False,
        clip_range=0.2,
        clip_range_vf=0.2,
        vf_coef=0.0,
        max_grad_norm=0.5,
        aux_batch_size=4,
        aux_max_pending=16,
        aux_max_ready=16,
        aux_max_age=2,
        aux_score_coef=0.1 if head in ("score", "both") else 0.0,
        aux_blind_coef=0.1 if head in ("blind", "both") else 0.0,
    )
    auxiliary = JointAuxiliary(
        args, model.obs_dim, F.N_HEADS, event_fields, torch.device("cpu")
    )
    auxiliary.record(0, slice(None), events)
    auxiliary.prepare_rollout(obs.unsqueeze(0), act.unsqueeze(0), policy_version=1)
    auxiliary.prepare_minibatch(policy_version=1)
    if args.aux_score_coef:
        assert auxiliary.score_valid.all()
    if args.aux_blind_coef:
        assert auxiliary.blind_valid.all()
        assert auxiliary.blind_buffer.stats()["pending"] == 0

    # Construct the actual graph-update object without CUDA capture. Its real
    # _loss_impl still decides whether/where JointAuxiliary reaches the model.
    update = object.__new__(F.GraphedUpdate)
    update.model, update.a, update.f_w = model, args, None
    (
        update.f_obs,
        update.f_mask,
        update.f_act,
        update.f_logp,
        update.f_adv,
        update.f_ret,
        update.f_val,
    ) = (
        obs,
        mask,
        act,
        old_logp,
        torch.zeros(4),
        value,
        value,
    )
    indices, entropy = torch.arange(4), torch.tensor(0.0)
    update.auxiliary = None
    primary, _ = update._loss_impl(indices, entropy)
    assert primary.item() == 0.0
    update.auxiliary = auxiliary
    combined, _ = update._loss_impl(indices, entropy)
    assert torch.isfinite(combined) and combined.item() > 0
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    optimizer.zero_grad(set_to_none=True)
    assert F.apply_eager_update(combined, optimizer, model.parameters(), 0.5)
    for prefix in (
        ["encoder."]
        + (["score_head."] if args.aux_score_coef else [])
        + (["blind_head."] if args.aux_blind_coef else [])
    ):
        assert any(
            not torch.equal(parameter, before[name])
            for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        ), prefix
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all()
        if name.startswith(("pi_net.", "vf_net.", "action_head.", "value_head.")):
            assert torch.equal(
                parameter, before[name]
            ), "A supposedly zero primary loss changed a policy/value head"


def train_process(out, extra=(), timesteps=64, expect_success=True):
    source = Path(F.__file__).resolve()
    child = """
import hashlib, pathlib, sys
from joker_env import fast_ppo
expected_path, expected_sha, *arguments = sys.argv[1:]
actual = pathlib.Path(fast_ppo.__file__).resolve()
assert actual == pathlib.Path(expected_path).resolve(), (actual, expected_path)
assert hashlib.sha256(actual.read_bytes()).hexdigest() == expected_sha
print('Verified training source:', actual, expected_sha, flush=True)
sys.argv = ['joker_env.fast_ppo', *arguments]
fast_ppo.main()
"""
    command = [
        sys.executable,
        "-c",
        child,
        str(source),
        hashlib.sha256(source.read_bytes()).hexdigest(),
        "--backend",
        "pyo3",
        "--compact-obs",
        "--net-arch",
        "8",
        "--n-envs",
        "4",
        "--n-steps",
        "8",
        "--batch-size",
        "4",
        "--n-epochs",
        "1",
        "--timesteps",
        str(timesteps),
        "--seed",
        "417",
        "--rayon-threads",
        "1",
        "--torch-threads",
        "1",
        "--target-kl",
        "0",
        "--no-tensorboard",
        "--out",
        str(out),
        *extra,
    ]
    env = dict(
        os.environ,
        PYTHONPATH=str(source.parents[1]),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    result = subprocess.run(
        command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=60
    )
    if not expect_success:
        assert result.returncode != 0
        return result
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = torch.load(
        out / "ckpt_latest.pt", map_location="cpu", weights_only=False
    )
    rows = [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]
    assert rows and rows[-1]["policy_decisions"] == checkpoint["num_timesteps"]
    return checkpoint, rows


def adam_steps(state):
    return max(int(value["step"]) for value in state["state"].values())


@pytest.fixture(scope="module")
def trained_extras(tmp_path_factory):
    pytest.importorskip("joker_core")
    root = tmp_path_factory.mktemp("training-extras")
    results = {}
    for name, extra in METHODS.items():
        out = root / name
        checkpoint, rows = train_process(out, extra)
        results[name] = (out, checkpoint, rows)
    return results


@pytest.mark.parametrize("method", METHODS)
def test_legacy_extra_stages_complete_real_cpu_optimizer_steps(method, trained_extras):
    _, checkpoint, rows = trained_extras[method]
    counts = checkpoint["training_state"]["counters"]
    for key in (
        "ppo_updates_skipped_nonfinite",
        "critic_updates_skipped_nonfinite",
        "extra_updates_skipped_nonfinite",
    ):
        assert counts[key] == 0
        assert rows[-1][key] == 0
    assert all(
        torch.isfinite(value).all()
        for value in checkpoint["model"].values()
        if torch.is_floating_point(value)
    )
    if method == "critic_warmup":
        assert counts["critic_updates"] == 16
        assert counts["ppo_updates_completed"] == 0
        assert (
            adam_steps(checkpoint["training_state"]["extra_optimizers"][method]) == 16
        )
    else:
        assert counts["ppo_updates_completed"] == 16
        assert counts["extra_updates_completed"] > 0
        assert rows[-1]["extra_updates_completed"] == counts["extra_updates_completed"]
        if method == "ppg":
            assert counts["extra_updates_completed"] == 16
            assert (
                adam_steps(checkpoint["training_state"]["extra_optimizers"][method])
                == 16
            )
            assert adam_steps(checkpoint["optim"]) == 16
        else:
            assert (
                adam_steps(checkpoint["optim"])
                == 16 + counts["extra_updates_completed"]
            )


@pytest.mark.parametrize("method", ["ppg", "critic_warmup"])
def test_extra_optimizer_resume_changes_alignment_without_losing_moments(
    method, trained_extras
):
    out, before, _ = trained_extras[method]
    resumed, rows = train_process(out, [*METHODS[method], "--align-dims", "64"])
    assert resumed["num_timesteps"] == 128
    assert (
        resumed["model"]["vf_net.0.weight"].shape[1]
        > before["model"]["vf_net.0.weight"].shape[1]
    )
    previous = before["training_state"]["extra_optimizers"][method]
    current = resumed["training_state"]["extra_optimizers"][method]
    assert adam_steps(current) == adam_steps(previous) + 16
    first_moment = current["state"][0]["exp_avg"]
    assert first_moment.shape == resumed["model"]["vf_net.0.weight"].shape
    real_width = before["model"]["vf_net.0.weight"].shape[1]
    assert not first_moment[:, real_width:].any()
    assert torch.isfinite(first_moment).all()
    key = "critic_updates" if method == "critic_warmup" else "extra_updates_completed"
    assert (
        resumed["training_state"]["counters"][key]
        == before["training_state"]["counters"][key] + 16
    )
    assert rows[-1][key] == resumed["training_state"]["counters"][key]


@pytest.mark.parametrize(
    "old,new",
    [
        ((False, False), (True, False)),
        ((True, False), (False, False)),
        ((True, False), (True, True)),
        ((True, True), (True, False)),
        ((False, False), (True, True)),
    ],
)
def test_resume_rejects_optimizer_update_path_changes(old, new):
    base = {**TC.MODEL_DEFAULTS, "net_arch": [8], "compact_obs": True}
    prior = {**base, "cuda_graph": old[0], "epoch_graph": old[1]}
    requested = {**base, "cuda_graph": new[0], "epoch_graph": new[1]}
    checkpoint = {"args": prior, "reward_config": None}
    with pytest.raises(ValueError, match="cuda_graph|epoch_graph"):
        TC.validate_resume(checkpoint, requested, None)


@pytest.mark.parametrize("extra", [[], ["--cuda-graph", "--epoch-graph"]])
def test_ess_stop_never_silently_runs_on_unsupported_cpu_path(tmp_path, extra):
    result = train_process(
        tmp_path / "rejected", [*extra, "--ess-stop", "0.5"], expect_success=False
    )
    assert "--ess-stop" in result.stdout + result.stderr
    assert not (tmp_path / "rejected" / "ckpt_latest.pt").exists()


def test_epoch_ess_guard_is_reached_before_cuda_graph_construction(
    monkeypatch, tmp_path
):
    # Exercise the epoch-specific guard as if CUDA is eligible. Only setup is
    # mocked; no CUDA execution is claimed and graph allocation must not occur.
    original_train = F.train
    captured = []
    with monkeypatch.context() as context:
        context.setattr(
            sys,
            "argv",
            [
                "fast_ppo",
                "--backend",
                "pyo3",
                "--compact-obs",
                "--net-arch",
                "8",
                "--n-envs",
                "2",
                "--n-steps",
                "2",
                "--batch-size",
                "2",
                "--timesteps",
                "4",
                "--no-tensorboard",
                "--cuda-graph",
                "--epoch-graph",
                "--ess-stop",
                "0.5",
                "--out",
                str(tmp_path),
            ],
        )
        context.setattr(F, "train", captured.append)
        F.main()
    model = F.ActorCritic([8], compact=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        F.ActorCritic,
        "from_checkpoint_args",
        classmethod(lambda cls, args, compact: model),
    )
    monkeypatch.setattr(model, "to", lambda *args, **kwargs: model)
    monkeypatch.setattr(TC, "source_manifest", lambda *args, **kwargs: {})
    with pytest.raises(SystemExit, match="--ess-stop"):
        original_train(captured[0])


def parsed_options(monkeypatch, extra):
    captured = []
    with monkeypatch.context() as context:
        context.setattr(
            sys, "argv", ["fast_ppo", "--backend", "pyo3", "--no-tensorboard", *extra]
        )
        context.setattr(F, "train", captured.append)
        F.main()
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize("backend", ["grpc", "pyo3-pyreward"])
def test_legacy_training_backend_requires_explicit_truncation_state(
    monkeypatch, backend
):
    options = parsed_options(monkeypatch, ["--backend", backend])
    with pytest.raises(ValueError, match="native pyo3 backend"):
        F.validate_training_options(options)


def test_legacy_hazard_objective_is_rejected_before_training(monkeypatch):
    options = parsed_options(monkeypatch, ["--hazard-coef", "0.1"])
    with pytest.raises(
        ValueError, match="legacy --hazard-coef training path is disabled"
    ):
        F.validate_training_options(options)
