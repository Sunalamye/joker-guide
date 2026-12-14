"""Versioned training state and explicit resume / warm-start contracts."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_FORMAT_VERSION = 2
MODEL_DEFAULTS = {
    "net_arch": [512, 512, 256],
    "shared_trunk": False,
    "activation": "tanh",
    "value_mode": "mse",
    "embed_small": False,
    "deep_sets": False,
    "entity_attention": False,
    "entity_mask": False,
    "entity_hand_pool": False,
    "entity_cross": False,
    "entity_direct": False,
    "pointer_head": False,
    "aux_score_coef": 0.0,
    "aux_blind_coef": 0.0,
    "hazard_coef": 0.0,
}
SEMANTIC_DEFAULTS = {
    "seed": None,
    "cuda_graph": False,
    "epoch_graph": False,
    "deck": "red",
    "stake": "white",
    "endless": False,
    "smart_tarot": False,
    "auto_forced": False,
    "disable_action_types": [],
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "reward_norm": "welford",
    "relevant_heads": False,
    "n_envs": 128,
    "n_steps": 256,
    "batch_size": 4096,
    "n_epochs": 3,
    "learning_rate": 3e-4,
    "lr_schedule": "constant",
    "lr_final": None,
    "ent_coef": 0.06,
    "ent_final": 0.025,
    "vf_coef": 0.5,
    "clip_range": 0.2,
    "clip_range_vf": 0.2,
    "max_grad_norm": 0.5,
    "target_kl": 0.02,
    "normalize_advantage": True,
    "start_mode": "fresh",
    "amp": False,
    "encoder_amp": False,
    "amp_dtype": "fp16",
    "aux_batch_size": 256,
    "aux_max_pending": 32768,
    "aux_max_age": 8,
    "aux_max_ready": 32768,
    "double_buffer": False,
    "compact_obs": False,
    "qmc_sampling": False,
    "dynamic_loss_scale": False,
    "ess_stop": 0.0,
    "kl_check_every": 1,
    "stratify": False,
    "diverse_minibatch": False,
    "is_subsample": 0.0,
    "sil_coef": 0.0,
    "sil_vf_coef": 0.01,
    "sil_buffer": 131072,
    "sil_max_add": 4096,
    "sil_updates": 2,
    "cem_coef": 0.0,
    "cem_elite": 0.1,
    "ppg_aux_epochs": 0,
    "critic_warmup_iters": 0,
    "archive_store_p": 0.05,
    "archive_restart_p": 0.5,
    "archive_min_ante": 3,
    "archive_by_level": False,
    "plr_rho": 0.5,
    "seed_reuse": 2,
}


def architecture_config(args):
    """Stable inference semantics; coefficients only decide whether a head exists."""
    result = {k: args.get(k, default) for k, default in MODEL_DEFAULTS.items()}
    for name in ("aux_score_coef", "aux_blind_coef", "hazard_coef"):
        result[name] = float(result[name] or 0.0) > 0.0
    result["representation_schema"] = (
        "entity-presence-v1" if result["entity_mask"] else "legacy-v1"
    )
    result["action_schema"] = (
        "multidiscrete23-pointer-v1" if result["pointer_head"] else "multidiscrete23-v1"
    )
    return result


def architecture_fingerprint(args):
    payload = json.dumps(
        architecture_config(args), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_resume(checkpoint, args, reward_text):
    """A resume cannot silently become a different learning experiment."""
    if checkpoint.get("inference_only"):
        raise ValueError(
            "Inference exports cannot resume; use --init-weights for a warm-start"
        )
    old = checkpoint["args"]
    mismatches = []
    if architecture_config(old) != architecture_config(args):
        mismatches.append("architecture / auxiliary heads")
    for name, default in SEMANTIC_DEFAULTS.items():
        before, after = old.get(name, default), args.get(name, default)
        if name in ("deck", "stake"):
            before, after = before or default, after or default
        if name == "disable_action_types":
            before, after = sorted(set(before)), sorted(set(after))
        if before != after:
            mismatches.append(name)
    for name in ("aux_score_coef", "aux_blind_coef"):
        if float(old.get(name, 0.0)) != float(args.get(name, 0.0)):
            mismatches.append(name)
    # Compare the configuration bytes saved with the checkpoint, not a filename
    # that might have been edited since the previous process exited.
    before_reward = checkpoint.get("reward_config")
    before_reward = json.loads(before_reward) if before_reward else None
    after_reward = json.loads(reward_text) if reward_text else None
    if before_reward != after_reward:
        mismatches.append("reward_config contents")
    if mismatches:
        raise ValueError(
            "Resume configuration differs: "
            + ", ".join(mismatches)
            + ". Use --init-weights and a new output directory for a new experiment."
        )


def load_warm_start(model, state_dict):
    """Allow only explicitly listed new / changed auxiliary and value heads."""
    allowed = ("value_head.", "hazard_head.", "score_head.", "blind_head.", "popart.")
    state = dict(state_dict)
    current = model.state_dict()
    dropped = []
    for name in list(state):
        if name.startswith(allowed) and (
            name not in current or state[name].shape != current[name].shape
        ):
            state.pop(name)
            dropped.append(name)
    missing = [name for name in current if name not in state]
    unexpected = [name for name in state if name not in current]
    forbidden = [name for name in missing if not name.startswith(allowed)] + unexpected
    if forbidden:
        raise ValueError(
            "Unsupported warm-start parameter changes: " + ", ".join(forbidden[:12])
        )
    result = model.load_state_dict(state, strict=False)
    if set(result.missing_keys) != set(missing) or result.unexpected_keys:
        raise ValueError("Warm-start loader changed parameters outside its whitelist")
    return {"reinitialized": missing, "dropped": dropped}


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def restore_rng(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state.get("torch_cuda") and torch.cuda.is_available():
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Saved CUDA RNG device count differs from this runtime")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def source_manifest(args, device):
    """No credentials or environment dumps are included in provenance."""
    repo = Path(__file__).resolve().parents[3]

    def git(*parts):
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *parts], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    source_files = (
        "python-env/src/joker_env/fast_ppo.py",
        "python-env/src/joker_env/encoder.py",
        "python-env/src/joker_env/aux_targets.py",
        "python-env/src/joker_env/aux_training.py",
        "python-env/src/joker_env/gradient_diagnostics.py",
        "python-env/src/joker_env/training_contract.py",
        "python-env/src/joker_env/methods.py",
        "python-env/src/joker_env/obs_schema.py",
        "rust-engine/py/src/lib.rs",
        "rust-engine/py/src/training_events.rs",
        "rust-engine/src/service/step.rs",
        "rust-engine/src/lib.rs",
        "scripts/run_v011_experiments.py",
    )
    hashes = {
        name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
        for name in source_files
        if (repo / name).is_file()
    }
    native = {}
    try:
        import joker_core

        for path in Path(joker_core.__file__).parent.glob("*.so"):
            native[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    except ImportError:
        pass
    source_sha = git("rev-parse", "HEAD")
    return {
        "source_sha": source_sha,
        "source_dirty": (
            bool(git("status", "--porcelain", "--untracked-files=no"))
            if source_sha
            else None
        ),
        "source_hashes": hashes,
        "native_extension_hashes": native,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_count": __import__("os").cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "architecture": architecture_config(args),
        "architecture_fingerprint": architecture_fingerprint(args),
        "aux_target_schema": "decision-events-v1-blind-outcome-v1",
    }
