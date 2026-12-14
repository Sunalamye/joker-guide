"""Real CUDA gates. CPU runs report explicit skips, never GPU passes."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from joker_env.aux_training import JointAuxiliary
from joker_env.fast_ppo import (
    ActorCritic,
    GraphedEpoch,
    GraphedPolicy,
    GraphedUpdate,
    RustBatchEnv,
    N_HEADS,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a real CUDA device"
)


def fixture(*, amp=False, auxiliary=False, epoch=False):
    torch.manual_seed(71)
    dev = torch.device("cuda")
    env = RustBatchEnv(8, seed=71, compact=True, collect_events=True)
    obs, mask = env.reset()
    obs, mask = torch.tensor(obs, device=dev), torch.tensor(mask, device=dev)
    model = ActorCritic(
        [32],
        compact=True,
        entity_attention=True,
        entity_mask=True,
        entity_hand_pool=True,
        entity_direct=True,
        entity_cross=True,
        pointer_head=True,
        score_head=auxiliary,
        blind_head=auxiliary and not epoch,
    ).to(dev)
    model.configure_precision(amp=amp, encoder_amp=amp, amp_dtype="fp16")
    with torch.no_grad():
        dist, value = model(obs, mask)
        act = dist.mode()
        logp = dist.log_prob_heads(act).sum(-1)
    args = SimpleNamespace(
        batch_size=8,
        n_envs=8,
        n_steps=1,
        relevant_heads=False,
        normalize_advantage=True,
        clip_range=0.2,
        clip_range_vf=0.2,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.0,
        dynamic_loss_scale=False,
        aux_score_coef=0.1 if auxiliary else 0.0,
        aux_blind_coef=0.1 if auxiliary and not epoch else 0.0,
        aux_batch_size=8,
        aux_max_pending=16,
        aux_max_ready=16,
        aux_max_age=2,
    )
    bufs = (
        obs,
        mask,
        act,
        logp,
        torch.linspace(-1, 1, 8, device=dev),
        value + 0.3,
        value,
    )
    aux = (
        JointAuxiliary(args, model.obs_dim, N_HEADS, env.event_fields, dev)
        if auxiliary
        else None
    )
    if aux:
        aux.score_target.fill_(5.0)
        aux.score_valid.fill_(True)
        aux.blind_obs.copy_(obs)
        aux.blind_target.fill_(1.0)
        aux.blind_valid.fill_(True)
    return model, args, bufs, aux


def assert_finite(model):
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_encoder_amp_and_graph_policy_preserve_legal_actions():
    model, args, bufs, _ = fixture(amp=True)
    dtypes = []
    handles = [
        module.register_forward_hook(lambda _m, _i, out: dtypes.append(out.dtype))
        for module in model.encoder.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    dist, value = model(bufs[0], bufs[1])
    for handle in handles:
        handle.remove()
    assert dtypes and torch.float16 in dtypes, "encoder projections never entered FP16"
    assert dist.log_p.dtype == torch.float32 and value.dtype == torch.float32
    graph = GraphedPolicy(model, 8, False, torch.device("cuda"))
    # The graph uses Gumbel sampling: validate legality, not equality to argmax.
    actions, logp, values = graph(bufs[0], bufs[1])
    assert torch.isfinite(logp).all() and torch.isfinite(values).all()
    assert torch.all(dist.log_prob_heads(actions) > -1e7)
    assert_finite(model)


def test_eager_and_graph_fp32_update_agree():
    model, args, bufs, _ = fixture()
    eager = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5, fused=True)
    eager_opt = torch.optim.Adam(eager.parameters(), lr=1e-3, eps=1e-5, fused=True)
    graph = GraphedUpdate(model, opt, bufs, args, torch.device("cuda"))
    graph.ent_coef.fill_(0.02)
    baseline = object.__new__(GraphedUpdate)
    baseline.model, baseline.a, baseline.auxiliary, baseline.f_w = (
        eager,
        args,
        None,
        None,
    )
    (
        baseline.f_obs,
        baseline.f_mask,
        baseline.f_act,
        baseline.f_logp,
        baseline.f_adv,
        baseline.f_ret,
        baseline.f_val,
    ) = bufs
    indices = torch.arange(8, device="cuda")
    loss, _ = baseline._loss_impl(indices, torch.tensor(0.02, device="cuda"))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(eager.parameters(), args.max_grad_norm)
    eager_opt.step()
    verdict, _ = graph.step(indices)
    assert verdict == "ok"
    for name, value in model.state_dict().items():
        torch.testing.assert_close(
            value, eager.state_dict()[name], atol=3e-6, rtol=2e-5
        )


@pytest.mark.parametrize("compiled", [False, True])
def test_joint_graph_updates_encoder_and_both_auxiliary_heads(compiled):
    model, args, bufs, aux = fixture(amp=True, auxiliary=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5, fused=True)
    graph = GraphedUpdate(
        model,
        opt,
        bufs,
        args,
        torch.device("cuda"),
        compile_loss=compiled,
        auxiliary=aux,
    )
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    # Initial loss-scale overflows are retried with the actual production scaler.
    outcomes = []
    for _ in range(8):
        outcome, _ = graph.step(torch.arange(8, device="cuda"))
        outcomes.append(outcome)
        if outcome == "ok":
            break
    assert outcomes[-1] == "ok", outcomes
    for prefix in ("encoder.", "score_head.", "blind_head."):
        assert any(
            not torch.equal(p, before[name])
            for name, p in model.named_parameters()
            if name.startswith(prefix)
        ), prefix
    assert_finite(model)
    # Updating targets outside a captured graph must affect the next replay.
    old_loss = aux.last_losses.detach().clone()
    aux.score_target.fill_(-5.0)
    aux.blind_target.zero_()
    graph.step(torch.arange(8, device="cuda"))
    assert not torch.equal(aux.last_losses, old_loss)


def test_nonfinite_minibatch_skips_optimizer_and_keeps_weights():
    model, args, bufs, _ = fixture()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5, fused=True)
    graph = GraphedUpdate(model, opt, bufs, args, torch.device("cuda"))
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bufs[4].fill_(float("nan"))
    verdict, _ = graph.step(torch.arange(8, device="cuda"))
    assert verdict == "skip"
    assert not opt.state
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_epoch_graph_score_update_and_nonfinite_counters():
    model, args, bufs, aux = fixture(amp=True, auxiliary=True, epoch=True)
    opt = torch.optim.Adam(
        model.parameters(), lr=1e-3, eps=1e-5, fused=True, capturable=True
    )
    graph = GraphedEpoch(model, opt, bufs, args, torch.device("cuda"), 1, auxiliary=aux)
    for _ in range(8):
        graph.reset_stats()
        stop, stats, completed = graph.run_epoch(torch.arange(8, device="cuda"))
        if completed:
            break
    assert not stop and completed == 1
    assert graph.last_counts == {"attempted": 1, "nonfinite": 0}
    assert np.isfinite(stats).all()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    steps = [state["step"].clone() for state in opt.state.values()]
    bufs[4].fill_(float("nan"))
    graph.reset_stats()
    stop, stats, completed = graph.run_epoch(torch.arange(8, device="cuda"))
    assert completed == 0
    assert graph.last_counts == {"attempted": 1, "nonfinite": 1}
    assert np.isfinite(stats).all()
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(
        torch.equal(s, state["step"]) for s, state in zip(steps, opt.state.values())
    )
    assert_finite(model)


def test_graph_checkpoint_restores_same_fixed_minibatch_update(tmp_path):
    model, args, bufs, aux = fixture(amp=True, auxiliary=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-5, fused=True)
    graph = GraphedUpdate(model, opt, bufs, args, torch.device("cuda"), auxiliary=aux)
    indices = torch.arange(8, device="cuda")
    for _ in range(8):
        status, _ = graph.step(indices)
        if status == "ok":
            break
    assert status == "ok"
    path = tmp_path / "training.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optim": opt.state_dict(),
            "graph_scale": graph.scale_value,
            "good_steps": graph.good_steps,
        },
        path,
    )
    reference_status, _ = graph.step(indices)
    reference = {k: v.clone() for k, v in model.state_dict().items()}

    saved = torch.load(path, weights_only=False)
    restored, restored_args, restored_bufs, restored_aux = fixture(
        amp=True, auxiliary=True
    )
    restored.load_state_dict(saved["model"], strict=True)
    restored_opt = torch.optim.Adam(
        restored.parameters(), lr=1e-3, eps=1e-5, fused=True
    )
    restored_opt.load_state_dict(saved["optim"])
    replay = GraphedUpdate(
        restored,
        restored_opt,
        restored_bufs,
        restored_args,
        torch.device("cuda"),
        auxiliary=restored_aux,
    )
    replay.scale_value = saved["graph_scale"]
    replay.inv_scale.fill_(1.0 / replay.scale_value)
    replay.good_steps = saved["good_steps"]
    actual_status, _ = replay.step(indices)
    assert actual_status == reference_status == "ok"
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, reference[key], atol=2e-6, rtol=2e-5)
    for expected, actual in zip(opt.state.values(), restored_opt.state.values()):
        assert torch.equal(expected["step"], actual["step"])
        torch.testing.assert_close(
            expected["exp_avg"], actual["exp_avg"], atol=2e-6, rtol=2e-5
        )


@pytest.mark.parametrize("mode", ["eager_joint", "graph_joint", "epoch_score"])
def test_cuda_cli_training_resume_and_counters(tmp_path, mode):
    import joker_env.fast_ppo as production

    root = Path(__file__).resolve().parents[2]
    output = tmp_path / mode
    extra = ["--aux-blind-coef", "0.1"] if mode != "epoch_score" else ["--epoch-graph"]
    if mode != "eager_joint":
        extra += ["--cuda-graph", "--double-buffer", "--zero-copy", "--pinned-rollout"]
    else:
        extra += ["--aux-diagnostics-interval", "2"]
    command = [
        sys.executable,
        "-m",
        "joker_env.fast_ppo",
        "--backend",
        "pyo3",
        "--compact-obs",
        "--entity-attention",
        "--entity-mask",
        "--entity-direct",
        "--entity-cross",
        "--entity-hand-pool",
        "--pointer-head",
        "--amp",
        "--encoder-amp",
        "--net-arch",
        "32",
        "--n-envs",
        "8",
        "--n-steps",
        "8",
        "--batch-size",
        "32",
        "--n-epochs",
        "1",
        "--seed",
        "71",
        "--target-kl",
        "0",
        "--no-tensorboard",
        "--rayon-threads",
        "2",
        "--torch-threads",
        "2",
        "--auto-forced",
        "--aux-score-coef",
        "0.1",
        "--aux-batch-size",
        "16",
        "--disable-action-types",
        "0",
        "1",
        "2",
        "--out",
        str(output),
        *extra,
    ]
    env = dict(
        os.environ, PYTHONPATH=str(Path(production.__file__).resolve().parents[1])
    )

    def run(steps):
        result = subprocess.run(
            [*command, "--timesteps", str(steps)],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=100,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return torch.load(
            output / "ckpt_latest.pt", map_location="cpu", weights_only=False
        )

    before = run(256)
    after = run(64)
    first = before["training_state"]
    final = after["training_state"]
    assert after["num_timesteps"] == 320
    assert (
        final["counters"]["ppo_updates_completed"]
        > first["counters"]["ppo_updates_completed"]
        > 0
    )
    assert final["native_transitions"] >= 320
    assert final["schedule_end_steps"] == first["schedule_end_steps"]
    assert final["scaler"]
    if mode != "eager_joint":
        assert final["graph_scaler"]["scale"] > 0
    else:
        assert (
            final["auxiliary"]["gradient_diagnostics_last"]["primary"]["status"] == "ok"
        )
    assert all(torch.isfinite(value).all() for value in after["model"].values())
    assert any(
        not torch.equal(value, before["model"][name])
        for name, value in after["model"].items()
    )
