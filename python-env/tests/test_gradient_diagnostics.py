"""Analytic gradient oracles and observational-state contracts, without training."""

import json
import math
import random

import numpy as np
import pytest
import torch
from torch import nn

from joker_env.gradient_diagnostics import diagnose_gradients


class ToyModel(nn.Module):
    def __init__(self, width=2):
        super().__init__()
        self.encoder = nn.Linear(width, 1, bias=False, dtype=torch.float64)
        self.head = nn.Linear(width, 1, bias=False, dtype=torch.float64)
        self.dropout = nn.Dropout(0.5)
        with torch.no_grad():
            self.encoder.weight.zero_()


def linear_loss(model, coefficients):
    return (
        model.encoder.weight.flatten() * torch.tensor(coefficients, dtype=torch.float64)
    ).sum()


def assert_json_finite(report):
    json.dumps(report, allow_nan=False)


def test_weighted_gradient_geometry_matches_analytic_vector_oracle():
    model = ToyModel()
    primary = linear_loss(model, [3, 4])
    aligned = linear_loss(model, [6, 8]) + model.head.weight.sum() * 1000
    orthogonal = linear_loss(model, [-4, 3])
    report = diagnose_gradients(
        model, primary, {"aligned": (aligned, 0.25), "orthogonal": (orthogonal, 2.0)}
    )
    assert report["parameter_scope"]["names"] == ["encoder.weight"]
    assert report["primary"]["loss"] == 0.0
    assert report["primary"]["l2_norm"] == pytest.approx(5.0)
    aligned = report["auxiliary"]["aligned"]
    assert aligned["unweighted"]["l2_norm"] == pytest.approx(10.0)
    assert aligned["weighted"]["l2_norm"] == pytest.approx(2.5)
    assert aligned["comparison"]["weighted_to_primary_ratio"] == pytest.approx(0.5)
    assert aligned["comparison"]["cosine_to_primary"] == pytest.approx(1.0)
    assert aligned["comparison"]["conflicts_with_primary"] is False
    orthogonal = report["auxiliary"]["orthogonal"]
    assert orthogonal["weighted"]["l2_norm"] == pytest.approx(10.0)
    assert orthogonal["comparison"]["cosine_to_primary"] == pytest.approx(0.0)
    # Weighted gradients sum to [1.5, 2] + [-8, 6] = [-6.5, 8].
    expected_norm = math.hypot(-6.5, 8)
    total = report["combined_auxiliary"]
    assert total["l2_norm"] == pytest.approx(expected_norm)
    assert total["comparison"]["weighted_to_primary_ratio"] == pytest.approx(
        expected_norm / 5
    )
    assert total["comparison"]["cosine_to_primary"] == pytest.approx(
        12.5 / (5 * expected_norm)
    )
    assert_json_finite(report)


def test_opposing_tasks_cancel_as_vectors_and_negative_weight_flips_direction():
    model = ToyModel()
    primary = linear_loss(model, [3, 4])
    aligned = linear_loss(model, [6, 8])
    opposite = linear_loss(model, [-3, -4])
    report = diagnose_gradients(
        model, primary, {"a": (aligned, 0.25), "b": (opposite, 0.5)}
    )
    b = report["auxiliary"]["b"]["comparison"]
    assert b["cosine_to_primary"] == pytest.approx(-1.0)
    assert b["conflicts_with_primary"] is True
    total = report["combined_auxiliary"]
    assert total["status"] == "zero_norm" and total["l2_norm"] == 0.0
    assert total["comparison"]["weighted_to_primary_ratio"] == 0.0
    assert total["comparison"]["cosine_to_primary"] is None
    assert total["comparison"]["cosine_status"] == "auxiliary_zero_norm"
    flipped = diagnose_gradients(model, primary, {"b": (opposite, -0.5)})
    comparison = flipped["auxiliary"]["b"]["comparison"]
    assert comparison["cosine_to_primary"] == pytest.approx(1.0)
    assert comparison["conflicts_with_primary"] is False
    assert_json_finite(report)
    assert_json_finite(flipped)


def test_zero_primary_and_disconnected_tasks_have_explicit_undefined_status():
    model = ToyModel()
    primary = linear_loss(model, [0, 0])
    active = linear_loss(model, [3, 4])
    report = diagnose_gradients(
        model, primary, {"active": (active, 1.0), "constant": (torch.tensor(0.0), 1.0)}
    )
    assert report["primary"]["status"] == "zero_norm"
    assert report["primary"]["l2_norm"] == 0.0
    for item in report["auxiliary"].values():
        c = item["comparison"]
        assert c["weighted_to_primary_ratio"] is None
        assert c["cosine_to_primary"] is None
        assert c["conflicts_with_primary"] is None
        assert c["ratio_status"] == c["cosine_status"] == "primary_zero_norm"
    assert report["auxiliary"]["constant"]["unweighted"]["status"] == "disconnected"
    empty = diagnose_gradients(model, active, {})
    assert empty["combined_auxiliary"]["status"] == "empty"
    assert empty["combined_auxiliary"]["l2_norm"] == 0.0
    assert_json_finite(report)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_loss_is_not_turned_into_a_finite_gradient_claim(bad):
    model = ToyModel()
    primary = linear_loss(model, [3, 4])
    bad_loss = primary + bad  # Its formal derivative is finite, but loss is invalid.
    report = diagnose_gradients(model, primary, {"bad": (bad_loss, 0.1)})
    item = report["auxiliary"]["bad"]
    assert item["unweighted"]["loss"] is None
    assert item["unweighted"]["status"] == "nonfinite_loss"
    assert item["weighted"]["l2_norm"] is None
    assert item["comparison"]["weighted_to_primary_ratio"] is None
    assert report["combined_auxiliary"]["invalid_components"] == ["bad"]
    assert report["combined_auxiliary"]["l2_norm"] is None
    primary_bad = diagnose_gradients(model, bad_loss, {"valid": (primary, 1.0)})
    assert primary_bad["primary"]["status"] == "nonfinite_loss"
    assert primary_bad["auxiliary"]["valid"]["weighted"]["l2_norm"] == 5.0
    assert_json_finite(report)
    assert_json_finite(primary_bad)


def test_finite_loss_with_nonfinite_derivative_is_detected_and_not_serialized():
    model = ToyModel()
    primary = linear_loss(model, [3, 4])
    bad_gradient = model.encoder.weight.flatten()[0].sqrt()
    report = diagnose_gradients(model, primary, {"singular": (bad_gradient, 1.0)})
    raw = report["auxiliary"]["singular"]["unweighted"]
    assert raw["loss"] == 0.0 and raw["loss_status"] == "ok"
    assert raw["status"] == "nonfinite_gradient" and raw["l2_norm"] is None
    assert report["combined_auxiliary"]["status"] == "invalid_component"
    assert_json_finite(report)


def test_float64_scaling_avoids_norm_overflow_and_unrepresentable_ratio_is_null():
    model = ToyModel()
    tiny = linear_loss(model, [1e-300, 0])
    large = linear_loss(model, [1e100, 0])
    report = diagnose_gradients(model, tiny, {"large": (large, 1.0)})
    c = report["auxiliary"]["large"]["comparison"]
    assert report["primary"]["l2_norm"] == pytest.approx(1e-300, abs=0)
    assert c["weighted_to_primary_ratio"] is None
    assert c["ratio_status"] == "nonfinite_ratio"
    assert c["cosine_to_primary"] == 1.0
    near_limit = linear_loss(model, [1e308, 1e308])
    finite = diagnose_gradients(model, near_limit, {})
    assert finite["primary"]["l2_norm"] == pytest.approx(math.hypot(1e308, 1e308))
    overflow = diagnose_gradients(model, large, {"weighted": (near_limit, 2.0)})
    assert overflow["auxiliary"]["weighted"]["weighted"]["l2_norm"] is None
    assert_json_finite(report)
    assert_json_finite(finite)
    assert_json_finite(overflow)


class RandomBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.device = value.device
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        random.random()
        np.random.random()
        torch.rand(3, device=ctx.device)
        return gradient


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def assert_rng_equal(left, right):
    assert left[0] == right[0]
    assert left[1][0] == right[1][0]
    np.testing.assert_array_equal(left[1][1], right[1][1])
    assert left[1][2:] == right[1][2:]
    assert torch.equal(left[2], right[2])


def test_probe_preserves_grad_objects_parameters_modes_rng_and_retains_graph():
    model = ToyModel()
    model.train()
    model.encoder.eval()
    model.encoder.weight.grad = torch.full_like(model.encoder.weight, 7.0)
    model.head.weight.grad = None
    values = {name: p.detach().clone() for name, p in model.named_parameters()}
    original_grad = model.encoder.weight.grad
    modes = [module.training for module in model.modules()]
    features = RandomBackward.apply(model.encoder.weight.flatten())
    primary = (features * torch.tensor([3.0, 4.0])).sum()
    auxiliary = (features * torch.tensor([-1.0, 2.0])).sum()
    random.seed(32)
    np.random.seed(32)
    torch.manual_seed(32)
    before_rng = rng_state()
    one = diagnose_gradients(model, primary, {"a": (auxiliary, 0.5)})
    assert_rng_equal(before_rng, rng_state())
    two = diagnose_gradients(model, primary, {"a": (auxiliary, 0.5)})
    assert one == two
    assert_rng_equal(before_rng, rng_state())
    assert model.encoder.weight.grad is original_grad
    torch.testing.assert_close(original_grad, torch.full_like(original_grad, 7.0))
    assert model.head.weight.grad is None
    assert modes == [module.training for module in model.modules()]
    assert all(torch.equal(p, values[name]) for name, p in model.named_parameters())
    # The real backward remains possible and accumulates only once into old .grad.
    (primary + 0.5 * auxiliary).backward()
    torch.testing.assert_close(
        model.encoder.weight.grad, torch.tensor([[9.5, 12.0]], dtype=torch.float64)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires actual CUDA RNG")
def test_cuda_backward_rng_is_restored_without_parameter_gradient_accumulation():
    model = ToyModel().to("cuda")
    features = RandomBackward.apply(model.encoder.weight.flatten())
    loss = (features * features.new_tensor([3.0, 4.0])).sum()
    before_cpu, before_cuda = rng_state(), torch.cuda.get_rng_state_all()
    report = diagnose_gradients(model, loss, {"same": (loss, 0.1)})
    assert report["primary"]["l2_norm"] == pytest.approx(5.0)
    assert_rng_equal(before_cpu, rng_state())
    assert all(
        torch.equal(a, b) for a, b in zip(before_cuda, torch.cuda.get_rng_state_all())
    )
    assert all(p.grad is None for p in model.parameters())


def test_unused_frozen_and_explicit_shared_parameter_scopes_are_reported():
    model = ToyModel()
    model.encoder.register_parameter("unused", nn.Parameter(torch.zeros(3)))
    primary = linear_loss(model, [3, 4]) + model.head.weight.sum()
    report = diagnose_gradients(model, primary, {})
    assert report["primary"]["used_tensors"] == 1
    assert report["primary"]["unused_tensors"] == 1
    explicit = diagnose_gradients(model, primary, {}, parameter_prefixes=("head.",))
    assert explicit["parameter_scope"]["names"] == ["head.weight"]
    assert explicit["primary"]["l2_norm"] == pytest.approx(math.sqrt(2))
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    absent = diagnose_gradients(model, primary, {})
    assert absent["parameter_scope"]["tensors"] == 0
    assert absent["primary"]["status"] == "no_parameters"
    assert absent["primary"]["l2_norm"] is None
    assert_json_finite(absent)


def test_sparse_embedding_gradients_have_dense_equivalent_norm():
    model = nn.Module()
    model.encoder = nn.Embedding(4, 2, sparse=True, dtype=torch.float64)
    # Duplicate IDs produce uncoalesced sparse gradients that must accumulate.
    loss = model.encoder(torch.tensor([1, 1, 2])).sum()
    report = diagnose_gradients(model, loss, {})
    assert report["primary"]["l2_norm"] == pytest.approx(math.sqrt(10))


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), True, "0.1"])
def test_invalid_weights_fail_without_silently_clamping_or_changing_state(weight):
    model = ToyModel()
    loss = linear_loss(model, [3, 4])
    with pytest.raises(ValueError, match="finite real"):
        diagnose_gradients(model, loss, {"a": (loss, weight)})
    assert all(p.grad is None for p in model.parameters())


def test_vector_losses_and_implicit_string_scope_are_rejected():
    model = ToyModel()
    scalar = linear_loss(model, [3, 4])
    with pytest.raises(ValueError, match="scalar Tensor"):
        diagnose_gradients(model, scalar.reshape(1), {})
    with pytest.raises(TypeError, match="sequence of strings"):
        diagnose_gradients(model, scalar, {}, parameter_prefixes="encoder.")
    with pytest.raises(TypeError, match="sequence of strings"):
        diagnose_gradients(model, scalar, {}, parameter_prefixes=iter(["encoder."]))
