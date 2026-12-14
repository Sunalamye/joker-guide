#!/usr/bin/env python3
"""Profile actual PPO compute on a native rollout or a fixed observation bank.

Examples (from the repository root, with joker_env installed or on PYTHONPATH)::

    python scripts/update_profile.py --device cpu --net-arch 32 32 \
        --n-envs 4 --n-steps 16 --batch-size 32 --output profile.json
    python scripts/update_profile.py --checkpoint policy.pt --device cuda \
        --amp --encoder-amp --entity-attention --save-bank rollout.npz
    python scripts/update_profile.py --observations rollout.npz --device cuda

The reported rates describe repeated fixed-minibatch computation. They are not
environment FPS or end-to-end training SPS. Update profiling includes backward,
gradient clipping and a real optimizer step. No random/zero observation fallback
or fabricated PPO targets is provided.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from joker_env.fast_ppo import (
    ACTION_MASK_SIZE,
    ACTION_PARAM_SIZES,
    ActorCritic,
    GraphedUpdate,
    N_HEADS,
    RustBatchEnv,
    check_engine_compatible,
    engine_version,
)

PPO_FIELDS = ("obs", "mask", "act", "logp", "adv", "ret", "val")
ALIASES = {
    "act": "actions",
    "logp": "log_probs",
    "adv": "advantages",
    "ret": "returns",
    "val": "values",
}
MODEL_FLAGS = (
    "compact_obs",
    "shared_trunk",
    "embed_small",
    "deep_sets",
    "entity_attention",
    "entity_mask",
    "entity_hand_pool",
    "entity_cross",
    "entity_direct",
    "pointer_head",
    "amp",
    "encoder_amp",
    "relevant_heads",
    "auto_forced",
    "smart_tarot",
    "endless",
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Load model weights and architecture from this checkpoint",
    )
    p.add_argument(
        "--observations",
        type=Path,
        help="Fixed npz bank: obs, mask; PPO updates also require act/logp/adv/ret/val",
    )
    p.add_argument(
        "--save-bank",
        type=Path,
        help="Save the actual collected/loaded bank (obs float32, mask bool)",
    )
    p.add_argument(
        "--output", type=Path, help="Also write the JSON report to this file"
    )
    p.add_argument(
        "--trace", type=Path, help="Export the optional profiler Chrome trace"
    )
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument(
        "--windows",
        type=int,
        default=5,
        help="Independent steady-state timing windows (default 5)",
    )
    p.add_argument(
        "--iterations", type=int, default=10, help="Calls in each timing window"
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--profile-steps",
        type=int,
        default=3,
        help="Extra, untimed profiler calls; 0 disables profiling",
    )
    p.add_argument(
        "--forward-only",
        action="store_true",
        help="Accept obs/mask-only banks; do not create PPO targets",
    )
    p.add_argument(
        "--mode",
        choices=("eager", "compiled", "graph", "compiled-graph"),
        default="eager",
    )
    p.add_argument("--net-arch", nargs="+", type=int)
    p.add_argument("--activation", choices=("tanh", "relu", "silu"))
    p.add_argument("--align-dims", type=int)
    p.add_argument(
        "--value-mode", choices=("mse", "huber", "symlog", "hlgauss", "popart")
    )
    for name in MODEL_FLAGS:
        p.add_argument(
            "--" + name.replace("_", "-"),
            action=argparse.BooleanOptionalAction,
            default=None,
        )
    p.add_argument("--amp-dtype", choices=("fp16", "bf16"))
    p.add_argument("--deck")
    p.add_argument("--stake")
    p.add_argument("--reward-config", type=Path)
    p.add_argument("--disable-action-types", nargs="*", type=int)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--clip-range-vf", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.03)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument(
        "--target-kl",
        type=float,
        default=0.0,
        help="Default 0 keeps the repeated compute workload fixed",
    )
    return p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def build_model(a, dev):
    params = dict(
        net_arch=[512, 512, 256],
        compact_obs=True,
        activation="tanh",
        align_dims=0,
        value_mode="mse",
        deck="red",
        stake="white",
        amp_dtype="fp16",
        relevant_heads=False,
    )
    checkpoint = None
    if a.checkpoint is not None:
        checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        check_engine_compatible(checkpoint, "update_profile")
        params.update(checkpoint["args"])
    for name in MODEL_FLAGS + (
        "net_arch",
        "activation",
        "align_dims",
        "value_mode",
        "amp_dtype",
        "deck",
        "stake",
        "disable_action_types",
    ):
        value = getattr(a, name)
        if value is not None:
            params[name] = value
    model = ActorCritic.from_checkpoint_args(
        params, compact=bool(params["compact_obs"])
    ).to(dev)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
    model.configure_precision(
        bool(params.get("amp", False)),
        bool(params.get("encoder_amp", False)),
        params["amp_dtype"],
    )
    if (
        dev.type == "cuda"
        and model.amp
        and model.amp_dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("This CUDA device does not support BF16; use --amp-dtype fp16")
    # This benchmark measures main PPO. Unused auxiliary heads must not enter
    # GraphedUpdate's foreach gradient list, which requires an actual gradient.
    inactive = []
    for name, parameter in model.named_parameters():
        if name.startswith(("score_head.", "blind_head.", "hazard_head.")):
            parameter.requires_grad_(False)
            inactive.append(name)
    return model, params, inactive


def validate_bank(bank: dict, obs_dim: int, require_targets: bool) -> dict:
    """Validate external data before any CUDA allocation or optimizer update."""
    bank = dict(bank)
    for short, long in ALIASES.items():
        if short not in bank and long in bank:
            bank[short] = bank[long]
    if "obs" not in bank or "mask" not in bank:
        raise ValueError("An observation bank requires obs and mask arrays")
    obs = np.asarray(bank["obs"])
    if obs.ndim != 2 or obs.shape[0] == 0 or obs.shape[1] != obs_dim:
        raise ValueError(f"obs must have nonempty shape [B, {obs_dim}]")
    if not np.issubdtype(obs.dtype, np.number) or not np.isfinite(obs).all():
        raise ValueError("obs must contain finite numbers")
    n = len(obs)
    mask = np.asarray(bank["mask"])
    if mask.shape != (n, ACTION_MASK_SIZE) or not np.isin(mask, (0, 1)).all():
        raise ValueError(
            f"mask must have shape [B, {ACTION_MASK_SIZE}] and contain only 0/1"
        )
    if not mask[:, : ACTION_PARAM_SIZES[0]].any(axis=1).all():
        raise ValueError("Every observation must have a legal action type")
    bank["obs"] = np.ascontiguousarray(obs, dtype=np.float32)
    if not np.isfinite(bank["obs"]).all():
        raise ValueError("obs values overflow float32")
    bank["mask"] = np.ascontiguousarray(mask, dtype=bool)
    if not require_targets:
        return bank
    missing = [key for key in PPO_FIELDS[2:] if key not in bank]
    if missing:
        raise ValueError(
            "PPO bank is missing "
            + ", ".join(missing)
            + "; use --forward-only for obs/mask-only data"
        )
    act = np.asarray(bank["act"])
    if act.shape != (n, N_HEADS) or not np.issubdtype(act.dtype, np.integer):
        raise ValueError(f"act must be an integer array of shape [B, {N_HEADS}]")
    if np.any(act < 0) or np.any(act >= np.asarray(ACTION_PARAM_SIZES)):
        raise ValueError("act contains an out-of-range action parameter")
    if not bank["mask"][np.arange(n), act[:, 0]].all():
        raise ValueError("act contains a masked-out action type")
    bank["act"] = np.ascontiguousarray(act, dtype=np.int64)
    for key in ("logp", "adv", "ret", "val"):
        arr = np.asarray(bank[key])
        if (
            arr.shape != (n,)
            or not np.issubdtype(arr.dtype, np.number)
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"{key} must be a finite numeric vector of length B")
        bank[key] = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(bank[key]).all():
            raise ValueError(f"{key} values overflow float32")
    return bank


def collect_bank(model, params, a, dev):
    """Collect actual on-policy transitions and GAE, including time-limit bootstrap."""
    reward_path = a.reward_config or params.get("reward_config")
    reward_text = None
    if reward_path:
        reward_path = Path(reward_path)
        if not reward_path.is_file():
            raise ValueError(
                f"Checkpoint reward config is unavailable: {reward_path}; pass --reward-config"
            )
        reward_text = reward_path.read_text()
    env = RustBatchEnv(
        a.n_envs,
        seed=a.seed,
        compact=model.compact,
        collect_events=True,
        reward_config=reward_text,
        deck=params["deck"],
        stake=params["stake"],
        disable_types=params.get("disable_action_types", ()) or (),
        endless=bool(params.get("endless", False)),
        smart_tarot=bool(params.get("smart_tarot", False)),
        auto_forced=bool(params.get("auto_forced", False)),
    )
    seeds = (
        np.random.default_rng(a.seed)
        .integers(1, np.iinfo(np.int64).max, size=a.n_envs)
        .tolist()
    )
    obs, mask = env.reset(seeds)
    rows = {key: [] for key in ("obs", "mask", "act", "logp", "val")}
    rewards, dones, stages = [], [], []
    counts = Counter()
    field = {name: i for i, name in enumerate(env.event_fields)}
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(a.n_steps):
            ob = torch.as_tensor(obs, device=dev)
            ma = torch.as_tensor(mask, device=dev)
            dist, value = model(ob, ma)
            act = dist.sample()
            weight = model.head_weights(act, bool(params.get("relevant_heads", False)))
            logp = (dist.log_prob_heads(act) * weight).sum(-1)
            for key, data in (
                ("obs", ob),
                ("mask", ma),
                ("act", act),
                ("logp", logp),
                ("val", value),
            ):
                rows[key].append(data.detach().cpu().numpy().copy())
            obs, mask, reward, terminated, truncated, finished, terminal = env.step(
                act.cpu().numpy()
            )
            reward = np.asarray(reward, dtype=np.float32).copy()
            if terminal:
                idx = list(terminal)
                terminal_obs = torch.as_tensor(
                    np.stack([terminal[i] for i in idx]), device=dev
                )
                reward[idx] += a.gamma * model.value(terminal_obs).cpu().numpy()
            rewards.append(reward)
            dones.append(terminated | truncated)
            stages.append(env.events[:, field["pre_stage"]].copy())
            counts["native_transitions"] += int(
                env.events[:, field["native_transitions"]].sum()
            )
            counts["terminated"] += int(terminated.sum())
            counts["truncated"] += int(truncated.sum())
            counts["completed_episodes"] += len(finished)
        last_value = model.value(torch.as_tensor(obs, device=dev)).cpu().numpy()
    vals = np.stack(rows["val"])
    adv = np.empty_like(vals)
    carry = np.zeros(a.n_envs, dtype=np.float32)
    for t in reversed(range(a.n_steps)):
        live = 1.0 - np.asarray(dones[t], dtype=np.float32)
        next_value = last_value if t == a.n_steps - 1 else vals[t + 1]
        delta = rewards[t] + a.gamma * next_value * live - vals[t]
        carry = delta + a.gamma * a.gae_lambda * live * carry
        adv[t] = carry
    bank = {key: np.concatenate(value, axis=0) for key, value in rows.items()}
    bank.update(
        adv=adv.reshape(-1),
        ret=(adv + vals).reshape(-1),
        pre_stage=np.concatenate(stages),
    )
    metadata = {
        "kind": "native_rollout",
        "provenance_verified": True,
        "engine_version": engine_version(),
        "environment_seeds": [str(seed) for seed in seeds],
        "policy_decisions": a.n_steps * a.n_envs,
        **dict(counts),
        "stage_counts": dict(Counter(str(int(stage)) for stage in bank["pre_stage"])),
        "relevant_heads": bool(params.get("relevant_heads", False)),
        "gamma": a.gamma,
        "gae_lambda": a.gae_lambda,
        "reward_normalization": "none",
        "reward_config": str(reward_path) if reward_path else "engine_default",
        "collection_seconds": time.perf_counter() - started,
        "collection_is_instrumented_not_training_sps": True,
    }
    return bank, metadata


def load_bank(path):
    with np.load(path, allow_pickle=False) as data:
        bank = {key: data[key] for key in data.files if key != "metadata"}
        supplied = (
            json.loads(str(data["metadata"].item())) if "metadata" in data else None
        )
    return bank, {
        "kind": "external_npz",
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "provenance_verified": False,
        "supplied_metadata": supplied,
    }


def dtype_probe(model, obs, mask):
    """Observe the eager tensors; do not infer the SDPA backend from dtype."""
    dtypes, attention, handles = {}, [], []
    for name, module in model.encoder.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)):

            def hook(_module, _inputs, output, key=name):
                dtypes[key] = str(output.dtype)

            handles.append(module.register_forward_hook(hook))
    original = torch.nn.functional.scaled_dot_product_attention

    def observe(query, key, value, *args, **kwargs):
        attn_mask = kwargs.get("attn_mask", args[0] if args else None)
        attention.append(
            {
                "q_shape": list(query.shape),
                "q_dtype": str(query.dtype),
                "k_dtype": str(key.dtype),
                "v_dtype": str(value.dtype),
                "mask_dtype": str(attn_mask.dtype) if attn_mask is not None else None,
            }
        )
        return original(query, key, value, *args, **kwargs)

    try:
        with torch.no_grad(), patch.object(
            torch.nn.functional, "scaled_dot_product_attention", observe
        ):
            dist, value = model(obs, mask)
        return {
            "encoder_module_output_dtypes": dtypes,
            "sdpa_calls": attention,
            "log_probability_dtype": str(dist.log_p.dtype),
            "value_dtype": str(value.dtype),
        }
    finally:
        for handle in handles:
            handle.remove()


def measure(fn, a, dev):
    sync(dev)
    started = time.perf_counter()
    warmup_status = Counter(fn() for _ in range(a.warmup))
    sync(dev)
    warmup_seconds = time.perf_counter() - started
    windows = []
    for index in range(a.windows):
        sync(dev)
        started = time.perf_counter()
        statuses = Counter(fn() for _ in range(a.iterations))
        sync(dev)
        elapsed = time.perf_counter() - started
        windows.append(
            {
                "window": index,
                "seconds": elapsed,
                "ms_per_call": elapsed * 1000 / a.iterations,
                "statuses": dict(statuses),
                "completed_update_samples_per_second": statuses["ok"]
                * a.batch_size
                / elapsed,
                "forward_samples_per_second": statuses["forward"]
                * a.batch_size
                / elapsed,
            }
        )
    values = [window["ms_per_call"] for window in windows]
    return {
        "warmup_seconds": warmup_seconds,
        "warmup_statuses": dict(warmup_status),
        "iterations_per_window": a.iterations,
        "windows": windows,
        "median_ms_per_call": statistics.median(values),
        "min_ms_per_call": min(values),
        "max_ms_per_call": max(values),
    }


def make_updater(model, bufs, a, params, dev):
    args = SimpleNamespace(**vars(a))
    args.relevant_heads = bool(params.get("relevant_heads", False))
    args.normalize_advantage = True
    args.dynamic_loss_scale = True
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    opt = torch.optim.Adam(
        trainable, lr=a.learning_rate, eps=1e-5, fused=dev.type == "cuda"
    )
    counts = Counter()

    def optimizer_called(_opt, _args, _kwargs):
        counts["optimizer_step_calls"] += 1

    opt.register_step_post_hook(optimizer_called)
    mb = torch.arange(a.batch_size, dtype=torch.long, device=dev)
    entropy = torch.tensor(a.ent_coef, device=dev)
    if a.mode in ("graph", "compiled-graph"):
        updater = GraphedUpdate(
            model, opt, bufs, args, dev, compile_loss=a.mode == "compiled-graph"
        )
        updater.ent_coef.fill_(a.ent_coef)

        def execute():
            return updater.step(mb)[0]

    else:
        context = SimpleNamespace(
            model=model,
            a=args,
            auxiliary=None,
            f_w=None,
            **dict(zip(("f_" + key for key in PPO_FIELDS), bufs)),
        )

        def loss_fn(indices, ent):
            return GraphedUpdate._loss_impl(context, indices, ent)

        if a.mode == "compiled":
            loss_fn = torch.compile(
                loss_fn, dynamic=False, mode="max-autotune-no-cudagraphs"
            )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=dev.type == "cuda"
            and model.amp
            and model.amp_dtype == torch.float16,
        )

        def execute():
            opt.zero_grad(set_to_none=True)
            loss, stats = loss_fn(mb, entropy)
            if a.target_kl > 0 and stats[0].item() > 1.5 * a.target_kl:
                return "early"
            if not bool(torch.isfinite(loss)):
                return "skip"
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(trainable, a.max_grad_norm)
            if not bool(torch.isfinite(norm)):
                if scaler.is_enabled():
                    scaler.update(new_scale=max(1.0, scaler.get_scale() * 0.5))
                return "skip"
            scaler.step(opt)
            scaler.update()
            return "ok"

    def update():
        status = execute()
        counts["attempted"] += 1
        counts[status] += 1
        return status

    return update, counts


def profiler_report(fn, a, dev):
    if a.profile_steps == 0:
        return {"enabled": False}
    activities = [torch.profiler.ProfilerActivity.CPU]
    if dev.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    statuses = Counter()
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        for _ in range(a.profile_steps):
            statuses[fn()] += 1
        sync(dev)
    operators = []
    for event in prof.key_averages():
        if any(
            term in event.key.lower()
            for term in ("scaled_dot", "flash_attention", "efficient_attention")
        ):
            operators.append(
                {
                    "name": event.key,
                    "calls": event.count,
                    "self_cpu_us": event.self_cpu_time_total,
                    "self_device_us": getattr(event, "self_device_time_total", 0.0),
                }
            )
    kernels = {}
    for event in prof.events():
        if "cuda" in str(event.device_type).lower():
            aggregate = kernels.setdefault(
                event.name, {"name": event.name, "calls": 0, "device_us": 0.0}
            )
            aggregate["calls"] += 1
            aggregate["device_us"] += getattr(event, "self_device_time_total", 0.0)
    if a.trace:
        a.trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(a.trace))
    return {
        "enabled": True,
        "extra_calls": a.profile_steps,
        "statuses": dict(statuses),
        "sdpa_operators": operators,
        "sdpa_cuda_kernels": [
            event
            for event in kernels.values()
            if any(
                term in event["name"].lower() for term in ("attention", "attn", "fmha")
            )
        ],
        "cuda_kernels_top40": sorted(
            kernels.values(), key=lambda event: event["device_us"], reverse=True
        )[:40],
        "trace": str(a.trace) if a.trace else None,
    }


def run(a):
    for name in ("threads", "n_envs", "n_steps", "batch_size", "windows", "iterations"):
        if getattr(a, name) <= 0:
            raise ValueError(name + " must be positive")
    if a.warmup < 0 or a.profile_steps < 0:
        raise ValueError("warmup and profile-steps must be nonnegative")
    if a.trace and not a.profile_steps:
        raise ValueError("--trace requires --profile-steps > 0")
    if a.net_arch is not None and any(width <= 0 for width in a.net_arch):
        raise ValueError("net-arch widths must be positive")
    if not 0 <= a.gamma <= 1 or not 0 <= a.gae_lambda <= 1:
        raise ValueError("gamma and gae-lambda must lie in [0, 1]")
    if a.learning_rate <= 0 or a.max_grad_norm <= 0:
        raise ValueError("learning-rate and max-grad-norm must be positive")
    dev = torch.device(
        "cuda"
        if a.device == "auto" and torch.cuda.is_available()
        else "cpu" if a.device == "auto" else a.device
    )
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if dev.type != "cuda" and a.mode in ("graph", "compiled-graph"):
        raise ValueError("CUDA Graph modes require --device cuda")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    started = time.perf_counter()
    model, params, inactive = build_model(a, dev)
    if a.observations:
        bank, provenance = load_bank(a.observations)
    else:
        bank, provenance = collect_bank(model, params, a, dev)
    bank = validate_bank(bank, model.obs_dim, require_targets=not a.forward_only)
    if len(bank["obs"]) < a.batch_size:
        raise ValueError(
            f"Bank has {len(bank['obs'])} rows, fewer than batch-size {a.batch_size}"
        )
    if a.save_bank:
        a.save_bank.parent.mkdir(parents=True, exist_ok=True)
        with a.save_bank.open("wb") as handle:
            np.savez_compressed(
                handle, **bank, metadata=np.asarray(json.dumps(provenance))
            )
    indices = np.random.default_rng(a.seed).choice(
        len(bank["obs"]), a.batch_size, replace=False
    )
    keys = PPO_FIELDS[:2] if a.forward_only else PPO_FIELDS
    bufs = tuple(torch.as_tensor(bank[key][indices], device=dev) for key in keys)
    obs, mask = bufs[:2]
    observed = dtype_probe(model, obs, mask)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    @torch.no_grad()
    def encoder_forward():
        model.encode(obs)
        return "forward"

    @torch.no_grad()
    def policy_forward():
        model(obs, mask)
        return "forward"

    report = {
        "schema_version": 1,
        "scope": "fixed_minibatch_compute",
        "end_to_end_training_sps": None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "engine_version": engine_version(),
        "checkpoint": (
            {"path": str(a.checkpoint), "sha256": sha256(a.checkpoint)}
            if a.checkpoint
            else None
        ),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(a).items()
        },
        "model_configuration": params,
        "data_provenance": provenance,
        "bank_rows": len(bank["obs"]),
        "fixed_batch_indices": indices.tolist(),
        "auxiliary_training": False,
        "inactive_auxiliary_parameters": inactive,
        "hardware": {
            "platform": platform.platform(),
            "device": str(dev),
            "threads": a.threads,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        },
        "precision": {
            "amp_requested": model.amp,
            "encoder_amp_requested": model.encoder_amp,
            "cuda_autocast_enabled": model.amp and dev.type == "cuda",
            "amp_dtype": str(model.amp_dtype),
        },
        "observed_dtypes": observed,
        "forward_execution_mode": "eager",
        "dtype_probe_execution_mode": "eager",
        "encoder_forward": measure(encoder_forward, a, dev),
        "policy_value_forward": measure(policy_forward, a, dev),
    }
    update_counts = Counter()
    fn = policy_forward
    if not a.forward_only:
        setup = time.perf_counter()
        fn, update_counts = make_updater(model, bufs, a, params, dev)
        sync(dev)
        report["update_setup_seconds"] = time.perf_counter() - setup
        report["ppo_update"] = measure(fn, a, dev)
    else:
        report["ppo_update"] = None
    report["profiler"] = profiler_report(fn, a, dev)
    report["update_counts_including_warmup_and_profiler"] = {
        "attempted": update_counts["attempted"],
        "completed": update_counts["ok"],
        "skipped_nonfinite": update_counts["skip"],
        "skipped_kl": update_counts["early"],
        "optimizer_step_calls": update_counts["optimizer_step_calls"],
    }
    report["optimizer_steps_match_completed"] = (
        update_counts["optimizer_step_calls"] == update_counts["ok"]
    )
    report["all_parameters_finite"] = all(
        bool(torch.isfinite(parameter).all()) for parameter in model.parameters()
    )
    report["peak_vram_bytes"] = (
        torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
    )
    report["elapsed_seconds"] = time.perf_counter() - started
    report["success"] = (
        report["all_parameters_finite"]
        and report["optimizer_steps_match_completed"]
        and (a.forward_only or update_counts["ok"] > 0)
    )
    return report


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        report = run(a)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        p.error(str(exc))
    rendered = json.dumps(report, indent=2, allow_nan=False, default=str)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(rendered + "\n")
    print(rendered)
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
