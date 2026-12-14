#!/usr/bin/env python3
"""Measure learned representations on a fixed observation bank, offline.

Example::

    python scripts/representation_probe.py --checkpoint runs/b1/ckpt_latest.pt \
        --observations results/probe_bank.npz --output results/b1_probe.json

The bank is .npy [N, obs_dim], or .npz with ``obs`` and optional one-dimensional
``stage``, ``ante``, ``deck``, ``stake`` arrays.  The report hashes both inputs and
records deterministic selected rows.  A copied eager model is used; the original
model, mode, gradients, optimizer, and training RNG streams are not touched.
Rank/low-activity statistics are diagnostics, not a plasticity-collapse verdict.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python-env" / "src"))


def activation_statistics(
    values: torch.Tensor, *, dormant_threshold: float = 0.01
) -> dict[str, Any]:
    """Centered singular-value entropy rank; relative mean-absolute inactivity.

    If s are singular values of X - mean(X), p=s/sum(s), effective rank is
    exp(-sum(p*log(p))).  This uses singular values, not covariance eigenvalues.
    Dormant fraction uses each unit's mean absolute *uncentered* activation,
    divided by the layer-wide mean absolute activation, with <= threshold.
    """
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("activation matrix must have shape [samples, features>0]")
    if not np.isfinite(dormant_threshold) or not 0 <= dormant_threshold < 1:
        raise ValueError("dormant_threshold must be in [0, 1)")
    x = values.detach().to(device="cpu", dtype=torch.float64)
    n, d = x.shape
    result: dict[str, Any] = {"sample_count": n, "feature_count": d}
    if n == 0:
        return {
            **result,
            "status": "no_samples",
            "effective_rank": None,
            "dormant_fraction": None,
        }
    if not torch.isfinite(x).all():
        raise ValueError("non-finite activation; do not silently omit damaged rows")
    centered = x - x.mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    total = singular.sum()
    if float(total) == 0.0:
        effective_rank = 0.0
        numerical_rank = 0
    else:
        p = singular / total
        entropy = -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum()
        effective_rank = float(entropy.exp())
        tolerance = singular.max() * max(n, d) * torch.finfo(singular.dtype).eps
        numerical_rank = int((singular > tolerance).sum())
    per_unit = x.abs().mean(0)
    mean_abs = per_unit.mean()
    relative = per_unit / mean_abs.clamp_min(torch.finfo(x.dtype).tiny)
    ceiling = min(max(n - 1, 0), d)
    return {
        **result,
        "status": "ok" if n > 1 else "insufficient_samples_for_rank",
        "effective_rank": effective_rank,
        "numerical_rank": numerical_rank,
        "rank_ceiling": ceiling,
        "effective_rank_fraction": effective_rank / ceiling if ceiling else None,
        "dormant_fraction": float((relative <= dormant_threshold).double().mean()),
        "dormant_threshold_relative": dormant_threshold,
        "mean_abs_activation": float(mean_abs),
        "rms_activation": float(x.square().mean().sqrt()),
        "mean_feature_std": float(centered.square().mean(0).sqrt().mean()),
    }


def stratified_indices(
    n: int, limit: int, strata: Mapping[str, np.ndarray] | None = None
) -> np.ndarray:
    """Deterministic round-robin over joint strata, with no RNG consumption."""
    if n <= 0 or limit <= 0:
        raise ValueError("the bank and sample limit must be positive")
    strata = {} if strata is None else dict(strata)
    for name, values in strata.items():
        if np.asarray(values).shape != (n,):
            raise ValueError(f"stratum {name} must have one entry per observation")
    if not strata or limit >= n:
        return np.arange(min(n, limit), dtype=np.int64)
    fields = sorted(strata)
    groups: dict[tuple[str, ...], deque[int]] = defaultdict(deque)
    for i in range(n):
        key = tuple(str(strata[name][i]) for name in fields)
        groups[key].append(i)
    active = deque(groups[key] for key in sorted(groups))
    selected = []
    while active and len(selected) < limit:
        group = active.popleft()
        selected.append(group.popleft())
        if group:
            active.append(group)
    return np.asarray(selected, dtype=np.int64)


@contextmanager
def _preserve_rng(device: torch.device):
    np_state = np.random.get_state()
    py_state = random.getstate()
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def probe_model(
    model: torch.nn.Module,
    observations: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 128,
    dormant_threshold: float = 0.01,
    strata: Mapping[str, np.ndarray] | None = None,
    stratum_min_samples: int = 16,
) -> dict[str, Any]:
    """Probe a model copy, separating learned activations from raw/padded input."""
    obs = np.asarray(observations, dtype=np.float32)
    if obs.ndim != 2 or len(obs) == 0 or not np.isfinite(obs).all():
        raise ValueError("observations must be a nonempty finite [N, obs_dim] bank")
    if batch_size <= 0 or stratum_min_samples < 2:
        raise ValueError("batch_size must be positive and stratum_min_samples >= 2")
    device = torch.device(device)
    strata = {} if strata is None else {k: np.asarray(v) for k, v in strata.items()}
    for name, values in strata.items():
        if values.shape != (len(obs),):
            raise ValueError(f"stratum {name} has the wrong length")
    features: dict[str, list[torch.Tensor]] = defaultdict(list)
    row_ids: dict[str, list[torch.Tensor]] = defaultdict(list)
    started = time.perf_counter()

    def record(name: str, value: torch.Tensor, rows: torch.Tensor) -> None:
        features[name].append(value.detach().float().cpu())
        row_ids[name].append(rows.detach().long().cpu())

    with _preserve_rng(device), torch.inference_mode():
        copied = copy.deepcopy(model).to(device).eval()
        if obs.shape[1] != copied.encoder.in_dim:
            raise ValueError("observation bank width does not match checkpoint")
        embedded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        phis: dict[str, torch.Tensor] = {}
        handles = []
        for vocab, embedding in copied.encoder.emb.items():

            def save_embedding(module, args, output, name=vocab):
                embedded[name] = (args[0], output)

            handles.append(embedding.register_forward_hook(save_embedding))
        if copied.encoder.deep_sets:
            for group, phi in copied.encoder.phi.items():

                def save_phi(module, args, output, name=group):
                    phis[name] = output

                handles.append(phi.register_forward_hook(save_phi))
        try:
            for start in range(0, len(obs), batch_size):
                end = min(start + batch_size, len(obs))
                batch = torch.as_tensor(obs[start:end], device=device)
                rows = torch.arange(start, end, device=device)
                if copied.encoder.entity_attention:
                    with torch.autocast(
                        "cuda",
                        dtype=getattr(copied, "amp_dtype", torch.float16),
                        enabled=bool(
                            getattr(copied, "amp", False)
                            and getattr(copied, "encoder_amp", False)
                            and batch.is_cuda
                        ),
                    ):
                        encoded, context, entities, presence = (
                            copied.encoder.forward_entities(batch)
                        )
                    record("encoder.context", context, rows)
                    for group, tokens in entities.items():
                        valid = presence[group]
                        token_rows = rows[:, None].expand_as(valid)
                        record(
                            f"encoder.{group}.tokens.valid",
                            tokens[valid],
                            token_rows[valid],
                        )
                        record(
                            f"encoder.{group}.tokens.empty",
                            tokens[~valid],
                            token_rows[~valid],
                        )
                        lo, hi = copied.encoder.feature_slices[f"{group}.slots"]
                        projected = encoded[:, lo:hi].reshape(
                            len(batch), tokens.shape[1], -1
                        )
                        record(
                            f"encoder.{group}.projected.valid",
                            projected[valid],
                            token_rows[valid],
                        )
                        lo, hi = copied.encoder.feature_slices[f"{group}.pool"]
                        has_entity = valid.any(1)
                        record(
                            f"encoder.{group}.pool.valid",
                            encoded[has_entity, lo:hi],
                            rows[has_entity],
                        )
                else:
                    encoded = copied.encode(batch)
                    if copied.encoder.deep_sets:
                        presence = copied.encoder.entity_presence(batch)
                        for group, values in phis.items():
                            valid = presence[group]
                            token_rows = rows[:, None].expand_as(valid)
                            record(
                                f"encoder.{group}.phi.valid",
                                values[valid],
                                token_rows[valid],
                            )
                            record(
                                f"encoder.{group}.phi.empty",
                                values[~valid],
                                token_rows[~valid],
                            )
                for vocab, (ids, values) in embedded.items():
                    valid = ids > 0
                    token_rows = rows[:, None].expand_as(ids)
                    record(f"embedding.{vocab}.valid", values[valid], token_rows[valid])
                    record(
                        f"embedding.{vocab}.empty", values[~valid], token_rows[~valid]
                    )
                hidden = copied._hidden(copied.pi_net, encoded, batch.is_cuda)
                record("policy.hidden", hidden, rows)
                value_hidden = (
                    hidden
                    if copied.shared_trunk
                    else copied._hidden(copied.vf_net, encoded, batch.is_cuda)
                )
                record("value.hidden", value_hidden, rows)
        finally:
            for handle in handles:
                handle.remove()

    layers = {}
    for name, chunks in features.items():
        matrix = torch.cat(chunks, 0)
        indices = torch.cat(row_ids[name], 0).numpy()
        layer = activation_statistics(matrix, dormant_threshold=dormant_threshold)
        by_stratum = {}
        for field, labels in strata.items():
            groups = {}
            for label in np.unique(labels):
                selected = labels[indices] == label
                if int(selected.sum()) >= stratum_min_samples:
                    groups[str(label)] = activation_statistics(
                        matrix[selected], dormant_threshold=dormant_threshold
                    )
            if groups:
                by_stratum[field] = groups
        layer["by_stratum"] = by_stratum
        layers[name] = layer
    return {
        "schema_version": 1,
        "observation_count": len(obs),
        "device": str(device),
        "elapsed_seconds": time.perf_counter() - started,
        "definitions": {
            "effective_rank": "exp(entropy(normalized singular values of centered activations))",
            "dormant_fraction": "mean(unit mean-absolute activation / layer mean-absolute activation <= threshold)",
            "passthrough": "raw keep, one-hot passthrough, and alignment padding are excluded",
            "scope": "fixed-bank diagnostics only; low rank is not a collapse/plasticity verdict",
        },
        "stratum_counts": {
            name: {
                str(label): int((values == label).sum()) for label in np.unique(values)
            }
            for name, values in strata.items()
        },
        "layers": layers,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=2048)
    parser.add_argument("--stratum-min-samples", type=int, default=16)
    parser.add_argument("--dormant-threshold", type=float, default=0.01)
    args = parser.parse_args()
    from joker_env.fast_ppo import ActorCritic, check_engine_compatible

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    check_engine_compatible(checkpoint, "representation probe")
    saved = checkpoint["args"]
    model = ActorCritic.from_checkpoint_args(
        saved, compact=bool(saved.get("compact_obs", False))
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.configure_precision(
        saved.get("amp", False),
        saved.get("encoder_amp", False),
        saved.get("amp_dtype", "fp16"),
    )
    bank = np.load(args.observations, allow_pickle=False)
    strata = {}
    if isinstance(bank, np.lib.npyio.NpzFile):
        with bank:
            observations = bank["obs"].copy()
            strata = {
                name: bank[name].copy()
                for name in ("stage", "ante", "deck", "stake")
                if name in bank
            }
    else:
        observations = bank
    if observations.ndim != 2 or observations.shape[1] != model.obs_dim:
        raise ValueError("bank must have shape [N, checkpoint observation width]")
    # 兩種 observation layout 都以 scalars 開頭；由原生規格 index 3/1 還原。
    strata.setdefault("stage", np.rint(observations[:, 3] * 4).astype(np.int64))
    strata.setdefault("ante", np.rint(observations[:, 1] * 8).astype(np.int64))
    selected = stratified_indices(len(observations), args.max_samples, strata)
    report = probe_model(
        model,
        observations[selected],
        device=args.device,
        batch_size=args.batch_size,
        dormant_threshold=args.dormant_threshold,
        strata={name: values[selected] for name, values in strata.items()},
        stratum_min_samples=args.stratum_min_samples,
    )
    report["inputs"] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "observations": str(args.observations),
        "observations_sha256": _sha256(args.observations),
        "source_sha": checkpoint.get(
            "source_sha", checkpoint.get("provenance", {}).get("source_sha")
        ),
        "selected_indices": selected.tolist(),
        "selection": "deterministic round-robin over joint strata",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "observations": len(selected),
                "layers": len(report["layers"]),
            }
        )
    )


if __name__ == "__main__":
    main()
