"""Non-finite losses cannot mutate optimizer state or break telemetry."""

import json
from types import SimpleNamespace

import pytest
import torch

from joker_env.aux_training import JointAuxiliary
from joker_env.fast_ppo import apply_eager_update


@pytest.mark.parametrize(
    "fault", ["gradient_nan", "loss_inf_finite_gradient", "loss_nan"]
)
@pytest.mark.parametrize("scaler_enabled", [False, None])
def test_bad_update_keeps_weights_and_optimizer_pristine(fault, scaler_enabled):
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.Adam([parameter], lr=0.1)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=False) if scaler_enabled is False else None
    )
    loss = {
        "gradient_nan": lambda: parameter * float("nan"),
        "loss_inf_finite_gradient": lambda: parameter + float("inf"),
        "loss_nan": lambda: parameter + float("nan"),
    }[fault]()
    before = parameter.detach().clone()
    assert not apply_eager_update(loss, optimizer, [parameter], 0.5, scaler)
    assert torch.equal(parameter, before)
    assert not optimizer.state


def test_valid_eager_update_ignores_but_restores_graph_skip_flag():
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.Adam([parameter], lr=0.1)
    graph_skip = torch.tensor(1.0)
    optimizer.found_inf = graph_skip
    assert apply_eager_update(
        parameter.square(),
        optimizer,
        [parameter],
        0.5,
        torch.amp.GradScaler("cuda", enabled=False),
    )
    assert parameter < 2
    assert optimizer.state[parameter]["step"] == 1
    assert optimizer.found_inf is graph_skip and graph_skip == 1


def test_auxiliary_nonfinite_diagnostics_are_null_and_json_serializable():
    args = SimpleNamespace(n_steps=1, n_envs=1, aux_batch_size=1, aux_blind_coef=0.0)
    aux = JointAuxiliary(args, 2, 1, (), torch.device("cpu"))
    aux.last_losses.copy_(torch.tensor([float("nan"), float("inf")]))
    stats = aux.stats()
    assert stats["score_loss_last"] is None and stats["blind_loss_last"] is None
    assert stats["last_losses_finite"] == {"score": False, "blind": False}
    json.dumps(stats, allow_nan=False)
