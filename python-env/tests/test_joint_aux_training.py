"""Integration contracts for the 0.11 policy, auxiliary gradients and resume."""

from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from joker_env.aux_targets import masked_bce_loss, masked_huber_loss
from joker_env.env import ACTION_PARAM_SIZES
from joker_env.fast_ppo import ActorCritic, N_HEADS, RustBatchEnv
from joker_env.obs_layout import PARAM_COLUMN

ROOT = Path(__file__).resolve().parents[2]


def real_batch(n=4):
    env = RustBatchEnv(n, seed=211, compact=True, collect_events=True)
    obs, mask = env.reset()
    return torch.tensor(obs), torch.tensor(mask)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"entity_mask": True},
        {"entity_mask": True, "entity_cross": True},
        {
            "entity_mask": True,
            "entity_hand_pool": True,
            "entity_direct": True,
            "pointer_head": True,
        },
    ],
)
def test_all_policy_entrypoints_agree(options):
    torch.manual_seed(92)
    model = ActorCritic([16], compact=True, entity_attention=True, **options)
    obs, mask = real_batch()
    dist, value = model(obs, mask)
    policy = model.policy(obs, mask)
    raw_dist, raw, features = model.forward_raw_features(obs, mask)
    assert torch.equal(dist.log_p, policy.log_p)
    assert torch.equal(dist.log_p, raw_dist.log_p)
    assert torch.equal(value, model.value_of_raw(raw))
    assert torch.equal(value, model.value(obs))
    assert features.shape == (len(obs), model.encoder.out_dim)


@pytest.mark.parametrize("head", ["score", "blind"])
def test_auxiliary_loss_reaches_encoder_without_policy_loss(head):
    torch.manual_seed(28)
    model = ActorCritic(
        [16],
        compact=True,
        entity_attention=True,
        entity_mask=True,
        score_head=head == "score",
        blind_head=head == "blind",
    )
    obs, mask = real_batch()
    if head == "score":
        _, _, features = model.forward_raw_features(obs, mask)
        actions = torch.zeros((len(obs), N_HEADS), dtype=torch.long)
        actions[:, 0] = 17
        prediction = model.score_prediction(features, actions)
        loss = masked_huber_loss(
            prediction,
            torch.ones_like(prediction) * 5,
            torch.ones_like(prediction, dtype=torch.bool),
        )
    else:
        prediction = model.blind_prediction(obs)
        loss = masked_bce_loss(
            prediction,
            torch.ones_like(prediction),
            torch.ones_like(prediction, dtype=torch.bool),
        )
    loss.backward()
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads, "Auxiliary loss detached the encoder"
    assert all(torch.isfinite(g).all() for g in encoder_grads)
    assert sum(float(g.abs().sum()) for g in encoder_grads) > 0
    assert all(
        p.grad is None for p in model.pi_net.parameters()
    ), "Auxiliary-only loss unexpectedly used the policy MLP"
    assert getattr(model, f"{head}_head").weight.grad.abs().sum() > 0


def test_score_conditioning_ignores_irrelevant_action_heads():
    model = ActorCritic([16], compact=True, score_head=True)
    obs, _ = real_batch()
    features = model.encode(obs)
    actions = torch.zeros((len(obs), N_HEADS), dtype=torch.long)
    actions[:, 0] = 17
    changed = actions.clone()
    for col, width in enumerate(ACTION_PARAM_SIZES[1:], 1):
        changed[:, col] = width - 1
    assert torch.equal(
        model.score_prediction(features, actions),
        model.score_prediction(features, changed),
    )


def test_pointer_slot_mapping_and_untouched_action_types(monkeypatch):
    model = ActorCritic(
        [16], compact=True, entity_attention=True, entity_mask=True, pointer_head=True
    )
    obs, _ = real_batch()
    f, context, entities, presence = model.encoder.forward_entities(obs)
    entities = {name: value.detach().clone() for name, value in entities.items()}
    # Distinct shop tokens expose any fixed-slot collapse or reversed mapping.
    entities["shop"][:, :, 0] = torch.arange(1, 5).float()
    with torch.no_grad():
        model.pointer_queries["buy"].weight.zero_()
        model.pointer_queries["buy"].bias.zero_()
        model.pointer_queries["buy"].bias[0] = 1
    monkeypatch.setattr(
        model.encoder, "forward_entities", lambda _obs: (f, context, entities, presence)
    )
    before, _ = model._trunk(obs)
    entities["shop"] = entities["shop"].flip(1)
    after, _ = model._trunk(obs)
    col = PARAM_COLUMN[5]
    assert not torch.equal(before[:, col, :4], after[:, col, :4])
    assert torch.equal(before[:, col, :4].flip(1), after[:, col, :4])
    for other in range(N_HEADS):
        if other != col:
            assert torch.equal(before[:, other], after[:, other])


def _train(out, *, extra=(), timesteps=64):
    source = Path(sys.modules[ActorCritic.__module__].__file__).resolve()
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
        "--entity-attention",
        "--net-arch",
        "16",
        "--n-envs",
        "4",
        "--n-steps",
        "8",
        "--batch-size",
        "16",
        "--n-epochs",
        "1",
        "--timesteps",
        str(timesteps),
        "--seed",
        "417",
        "--rayon-threads",
        "2",
        "--no-tensorboard",
        "--out",
        str(out),
        *extra,
    ]
    env = dict(os.environ, PYTHONPATH=str(source.parents[1]), CUDA_VISIBLE_DEVICES="")
    done = subprocess.run(
        command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=60
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return torch.load(out / "ckpt_latest.pt", map_location="cpu", weights_only=False)


def test_training_seed_controls_initialization_sampling_and_updates(tmp_path):
    a = _train(tmp_path / "a")
    b = _train(tmp_path / "b")
    assert a["model"].keys() == b["model"].keys()
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["training_state"]["counters"]["ppo_updates_completed"] > 0


def test_joint_train_checkpoint_resume_and_event_metrics(tmp_path):
    out = tmp_path / "joint"
    extra = [
        "--double-buffer",
        "--auto-forced",
        "--entity-mask",
        "--pointer-head",
        "--aux-score-coef",
        "0.1",
        "--aux-blind-coef",
        "0.1",
        "--aux-batch-size",
        "16",
        "--aux-diagnostics-interval",
        "2",
    ]
    first = _train(out, extra=extra, timesteps=128)
    assert first["checkpoint_format_version"] == 2
    assert first["training_state"]["auxiliary"]["blind_queue"]
    assert first["training_state"]["native_transitions"] >= 128
    before = first["training_state"]["counters"]["ppo_updates_completed"]
    resumed = _train(out, extra=extra, timesteps=64)
    assert resumed["num_timesteps"] == 192
    assert resumed["training_state"]["counters"]["ppo_updates_completed"] > before
    assert (
        resumed["training_state"]["iterations"] > first["training_state"]["iterations"]
    )
    assert (
        resumed["training_state"]["schedule_end_steps"]
        == first["training_state"]["schedule_end_steps"]
    )
    assert resumed["training_state"]["resume_semantics"].endswith("queues_discarded")
    model = ActorCritic.from_checkpoint_args(resumed["args"], True)
    model.load_state_dict(resumed["model"], strict=True)
    obs, mask = real_batch()
    assert torch.isfinite(model.value(obs)).all()
    assert torch.isfinite(model.policy(obs, mask).log_p).all()
    rows = [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]
    assert rows[-1]["policy_decisions"] == 192
    assert rows[-1]["ppo_updates_skipped_nonfinite"] == 0
    diagnostics = rows[-1]["auxiliary"]["gradient_diagnostics_last"]
    assert diagnostics["primary"]["status"] == "ok"
    assert diagnostics["primary"]["l2_norm"] > 0
    assert set(diagnostics["auxiliary"]) == {"score", "blind"}
