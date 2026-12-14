"""Low-frequency, read-only gradient geometry on a fixed batch.

Call ``diagnose_gradients`` with the *unscaled*, scalar primary objective and a
mapping ``name -> (unscaled auxiliary loss, weight)`` before backward/clip. The
default parameter scope is the learned encoder, never the auxiliary heads.
Explicit prefixes can select another shared representation. This function does
not perform a forward pass, invent labels, choose weights, or mutate an optimizer.

Measurements use detached CPU float64 gradients. That transfer/synchronization
cost belongs in diagnostic overhead; this is not a CUDA graph operation. The
autograd graph is retained for the subsequent actual training backward. Standard
autograd does not accumulate into ``parameter.grad`` here, and Python/NumPy/Torch
RNG states are restored even if a custom backward consumes random numbers.

Zero norms are reported as 0 with a status. Cosine is undefined if either norm is
zero; a ratio with a zero primary norm is also undefined. Non-finite losses,
gradients, norms, or ratios use JSON null plus a reason, never NaN/Infinity.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from numbers import Real

import numpy as np
import torch

GRADIENT_DIAGNOSTICS_SCHEMA_VERSION = 1


@contextmanager
def _preserve_rng():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _validate_loss(loss: torch.Tensor, name: str) -> None:
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or loss.is_complex():
        raise ValueError(f"{name} must be a real scalar Tensor before AMP scaling")


def _gradient_summary(gradients, *, empty_status="disconnected"):
    if gradients is None:
        return {
            "status": "unavailable",
            "l2_norm": None,
            "used_tensors": None,
            "unused_tensors": None,
        }
    used = [g for g in gradients if g is not None]
    result = {
        "status": "ok",
        "l2_norm": 0.0,
        "used_tensors": len(used),
        "unused_tensors": len(gradients) - len(used),
    }
    if not used:
        result["status"] = empty_status
        return result
    if any(not bool(torch.isfinite(g).all()) for g in used):
        result.update(status="nonfinite_gradient", l2_norm=None)
        return result
    norm = 0.0
    for gradient in used:
        if not gradient.numel():
            continue
        scale = float(gradient.abs().max())
        if scale:
            # Scaling first avoids squaring a finite float64 value into infinity.
            block_norm = scale * math.sqrt(float(((gradient / scale) ** 2).sum()))
            norm = math.hypot(norm, block_norm)
    if not math.isfinite(norm):
        result.update(status="nonfinite_norm", l2_norm=None)
    else:
        result.update(status="ok" if norm else "zero_norm", l2_norm=norm)
    return result


def _probe(loss, parameters):
    value = float(loss.detach().cpu())
    report = {
        "loss": value if math.isfinite(value) else None,
        "loss_status": "ok" if math.isfinite(value) else "nonfinite_loss",
    }
    if not math.isfinite(value) or not parameters:
        report.update(_gradient_summary(None))
        report["status"] = "nonfinite_loss" if parameters else "no_parameters"
        return report, None
    if not loss.requires_grad:
        gradients = [None] * len(parameters)
    else:
        raw = torch.autograd.grad(
            loss, parameters, retain_graph=True, allow_unused=True, create_graph=False
        )
        gradients = [
            (
                None
                if gradient is None
                else (gradient.to_dense() if gradient.is_sparse else gradient)
                .detach()
                .to(device="cpu", dtype=torch.float64)
                .reshape(-1)
            )
            for gradient in raw
        ]
    report.update(_gradient_summary(gradients))
    return report, gradients


def _comparison(primary, auxiliary, primary_gradients, auxiliary_gradients):
    result = {
        "weighted_to_primary_ratio": None,
        "ratio_status": "unavailable",
        "cosine_to_primary": None,
        "cosine_status": "unavailable",
        "conflicts_with_primary": None,
    }
    pnorm, anorm = primary["l2_norm"], auxiliary["l2_norm"]
    if pnorm is None or anorm is None:
        reason = (
            "primary_" + primary["status"]
            if pnorm is None
            else "auxiliary_" + auxiliary["status"]
        )
        result.update(ratio_status=reason, cosine_status=reason)
        return result
    if pnorm == 0:
        result.update(
            ratio_status="primary_zero_norm", cosine_status="primary_zero_norm"
        )
        return result
    ratio = anorm / pnorm
    result.update(
        weighted_to_primary_ratio=ratio if math.isfinite(ratio) else None,
        ratio_status="ok" if math.isfinite(ratio) else "nonfinite_ratio",
    )
    if anorm == 0:
        result["cosine_status"] = "auxiliary_zero_norm"
        return result
    dot = math.fsum(
        float(((p / pnorm) * (a / anorm)).sum())
        for p, a in zip(primary_gradients, auxiliary_gradients)
        if p is not None and a is not None
    )
    if not math.isfinite(dot):
        result["cosine_status"] = "nonfinite_cosine"
        return result
    cosine = max(-1.0, min(1.0, dot))
    result.update(
        cosine_to_primary=cosine,
        cosine_status="ok",
        conflicts_with_primary=cosine < 0.0,
    )
    return result


def _sum_gradients(weighted_gradients, parameter_count):
    result = []
    for index in range(parameter_count):
        total = None
        for gradients in weighted_gradients:
            gradient = gradients[index]
            if gradient is not None:
                if total is None:
                    total = torch.zeros_like(gradient)
                total = total + gradient
        result.append(total)
    return result


def diagnose_gradients(
    model: torch.nn.Module,
    primary_loss: torch.Tensor,
    auxiliary_losses: Mapping[str, tuple[torch.Tensor, float]],
    *,
    parameter_prefixes: Sequence[str] = ("encoder.",),
) -> dict:
    """Return JSON-safe weighted gradient norms/ratios/cosines without .grad writes.

    ``primary_loss`` must already contain the intended policy/value/entropy
    objective exactly once. Pass raw losses, not ``GradScaler.scale(loss)``;
    comparing scalar loss values is not a substitute for this gradient ratio.
    Finite negative weights are supported mathematically and reverse direction;
    this diagnostic does not recommend a weight range or a decay schedule.

    Default scope uses trainable, deduplicated ``encoder.*`` parameters. For an
    explicitly shared MLP, a caller can add its actual registered prefix (e.g.
    ``("encoder.", "pi_net.")``). The exact selected names are returned so scopes
    cannot be silently compared across different model configurations.
    """
    _validate_loss(primary_loss, "primary_loss")
    if not isinstance(auxiliary_losses, Mapping):
        raise TypeError("auxiliary_losses must map names to (loss, weight)")
    if (
        not isinstance(parameter_prefixes, Sequence)
        or isinstance(parameter_prefixes, str)
        or not all(isinstance(prefix, str) for prefix in parameter_prefixes)
    ):
        raise TypeError("parameter_prefixes must be a sequence of strings")
    prefixes = tuple(parameter_prefixes)
    tasks = []
    for name, pair in auxiliary_losses.items():
        if not isinstance(name, str) or not name:
            raise ValueError("auxiliary task names must be nonempty strings")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{name} must contain (loss, weight)")
        loss, weight = pair
        _validate_loss(loss, name)
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError(f"{name} weight must be a finite real number")
        weight = float(weight)
        if not math.isfinite(weight):
            raise ValueError(f"{name} weight must be a finite real number")
        tasks.append((name, loss, weight))
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith(prefixes)
    ]
    parameters = [parameter for _, parameter in named]
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("gradient diagnostics must run outside CUDA graph capture")
    with _preserve_rng():
        primary, primary_gradients = _probe(primary_loss, parameters)
        auxiliary = {}
        weighted_gradients = []
        invalid = []
        for name, loss, weight in tasks:
            raw_report, gradients = _probe(loss, parameters)
            if gradients is None:
                weighted = None
                summary = _gradient_summary(None)
                summary["status"] = raw_report["status"]
            else:
                weighted = [None if g is None else g * weight for g in gradients]
                summary = _gradient_summary(weighted)
            if summary["l2_norm"] is None:
                invalid.append(name)
            else:
                weighted_gradients.append(weighted)
            auxiliary[name] = {
                "weight": weight,
                "unweighted": raw_report,
                "weighted": summary,
                "comparison": _comparison(
                    primary, summary, primary_gradients, weighted
                ),
            }
        combined = (
            None if invalid else _sum_gradients(weighted_gradients, len(parameters))
        )
        total = _gradient_summary(
            combined, empty_status="empty" if not tasks else "disconnected"
        )
        if invalid:
            total["status"] = "invalid_component"
        elif not parameters:
            total.update(status="no_parameters", l2_norm=None)
        total["invalid_components"] = invalid
        total["comparison"] = _comparison(primary, total, primary_gradients, combined)
        return {
            "schema_version": GRADIENT_DIAGNOSTICS_SCHEMA_VERSION,
            "loss_contract": "caller_provided_unscaled_objectives_before_clip",
            "parameter_scope": {
                "prefixes": list(prefixes),
                "names": [name for name, _ in named],
                "tensors": len(parameters),
                "elements": sum(parameter.numel() for parameter in parameters),
            },
            "primary": primary,
            "auxiliary": auxiliary,
            "combined_auxiliary": total,
        }
