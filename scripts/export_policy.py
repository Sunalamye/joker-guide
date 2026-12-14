#!/usr/bin/env python3
"""Export a trusted training checkpoint and verify both formats in a new process.

    PYTHONPATH=python-env/src python scripts/export_policy.py \
        --checkpoint runs/experiment/ckpt_latest.pt --out exports/experiment \
        --bank results/observation_bank.npz

The bank contains ``obs`` [B, observation width] and ``mask`` [B, 78]. An export
includes the frozen bank and reference outputs, so ``--verify-export DIR`` can
repeat the serialization check without the training checkpoint. This verifies
inference equivalence on that bank, not game strength or training resumption.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn

from joker_env.encoder import EMBED_DIMS, EMBED_DIMS_SMALL
from joker_env.fast_ppo import (
    ActorCritic,
    MaskedMultiCategorical,
    check_engine_compatible,
    engine_version,
    layout_fingerprint,
)
from joker_env.obs_layout import ACTION_MASK_SIZE
from joker_env import training_contract as TC

EXPORT_FORMAT_VERSION = 1
PAYLOAD_FILES = (
    "config.json",
    "policy.pt",
    "policy.safetensors",
    "verification_bank.npz",
    "verification_reference.npz",
)
BOOL_MODEL_FLAGS = (
    "shared_trunk",
    "embed_small",
    "deep_sets",
    "entity_attention",
    "entity_mask",
    "entity_hand_pool",
    "entity_cross",
    "entity_direct",
    "pointer_head",
    "compact_obs",
)
INFERENCE_PRECISION = {
    "dtype": "float32",
    "amp": False,
    "encoder_amp": False,
    "tf32": False,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _resolved_args(source_args: dict) -> dict:
    if not isinstance(source_args, dict) or "net_arch" not in source_args:
        raise ValueError("Checkpoint args must explicitly include net_arch")
    # Resolve legacy defaults once and store them explicitly in the export.
    args = {**TC.MODEL_DEFAULTS, "align_dims": 0, "compact_obs": False, **source_args}
    args = json.loads(json.dumps(args, allow_nan=False))
    for name in BOOL_MODEL_FLAGS:
        if not isinstance(args[name], bool):
            raise ValueError(f"Model flag {name} must be a JSON boolean")
    if (
        not isinstance(args["net_arch"], list)
        or not args["net_arch"]
        or any(
            not isinstance(width, int) or isinstance(width, bool) or width <= 0
            for width in args["net_arch"]
        )
    ):
        raise ValueError("net_arch must be a non-empty list of positive integer widths")
    if (
        not isinstance(args["align_dims"], int)
        or isinstance(args["align_dims"], bool)
        or args["align_dims"] < 0
    ):
        raise ValueError("align_dims must be a nonnegative integer")
    if args["activation"] not in ("tanh", "relu", "silu"):
        raise ValueError("Unsupported activation")
    if args["value_mode"] not in ("mse", "huber", "symlog", "hlgauss", "popart"):
        raise ValueError("Unsupported value_mode")
    args.update(amp=False, encoder_amp=False)
    return args


def _assert_model_configuration(model: ActorCritic, args: dict) -> None:
    """Same-shaped options must not disappear during checkpoint reconstruction."""
    expected = {
        "entity_attention": args["entity_attention"],
        "entity_mask": args["entity_mask"],
        "entity_hand_pool": args["entity_hand_pool"],
        "entity_cross": args["entity_cross"],
        "entity_direct": args["entity_direct"],
        "deep_sets": args["deep_sets"],
    }
    for name, value in expected.items():
        if bool(getattr(model.encoder, name)) != value:
            raise ValueError(f"Reconstructed encoder ignored {name}")
    if model.compact != args["compact_obs"] or model.align != args["align_dims"]:
        raise ValueError("Reconstructed observation or alignment configuration differs")
    if (
        model.shared_trunk != args["shared_trunk"]
        or (model.pi_net is model.vf_net) != args["shared_trunk"]
    ):
        raise ValueError("Reconstructed shared_trunk differs")
    if model.value_mode != args["value_mode"]:
        raise ValueError("Reconstructed value_mode differs")
    if bool(model.pointer_queries) != args["pointer_head"]:
        raise ValueError("Reconstructed model ignored pointer_head")
    for head, coefficient in (
        ("score_head", "aux_score_coef"),
        ("blind_head", "aux_blind_coef"),
        ("hazard_head", "hazard_coef"),
    ):
        if (getattr(model, head) is not None) != (float(args[coefficient] or 0) > 0):
            raise ValueError(f"Reconstructed model ignored {head}")
    dims = EMBED_DIMS_SMALL if args["embed_small"] else EMBED_DIMS
    if {name: layer.embedding_dim for name, layer in model.encoder.emb.items()} != dims:
        raise ValueError("Reconstructed embedding dimensions differ")
    activation = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}[args["activation"]]
    for net in (model.pi_net, model.vf_net):
        if [
            layer.out_features for layer in net if isinstance(layer, nn.Linear)
        ] != args["net_arch"]:
            raise ValueError("Reconstructed MLP widths differ")
        if any(not isinstance(net[i], activation) for i in range(1, len(net), 2)):
            raise ValueError("Reconstructed activation differs")


def _finite_state(state) -> None:
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint model must be a non-empty tensor state_dict")
    for name, tensor in state.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.is_complex()
        ):
            raise ValueError(f"Unsupported model tensor: {name}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite model tensor: {name}")


def _make_model(args: dict, state: dict, device: str = "cpu") -> ActorCritic:
    _finite_state(state)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        model = ActorCritic.from_checkpoint_args(args, bool(args["compact_obs"]))
    _assert_model_configuration(model, args)
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            f"Model state keys differ: {sorted(set(state) ^ set(expected))[:12]}"
        )
    aliases = {}
    for name, tensor in expected.items():
        if state[name].shape != tensor.shape:
            raise ValueError(f"Model state shape differs: {name}")
        # shared_trunk exposes two names for the same MLP. Inconsistent aliases
        # must fail rather than silently accepting the last load_state_dict copy.
        key = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
        )
        previous = aliases.setdefault(key, name)
        if previous != name and not torch.equal(state[previous], state[name]):
            raise ValueError(f"Conflicting shared tensors: {previous} / {name}")
    model.load_state_dict(state, strict=True)
    model = model.float().to(device).eval()
    model.configure_precision(amp=False, encoder_amp=False)
    _finite_state(model.state_dict())
    return model


def _load_checkpoint(data: bytes):
    # A training checkpoint includes optimizer / NumPy RNG objects. The CLI is
    # intentionally for the user's trusted training artifacts, not arbitrary code.
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if (
        not isinstance(checkpoint, dict)
        or "model" not in checkpoint
        or "args" not in checkpoint
    ):
        raise ValueError("Expected a fast_ppo training or inference checkpoint")
    version = checkpoint.get("checkpoint_format_version", 1)
    if not isinstance(version, int) or not 1 <= version <= TC.CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format: {version}")
    try:
        check_engine_compatible(checkpoint, "export")
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc
    args = _resolved_args(checkpoint["args"])
    if "architecture" in checkpoint and checkpoint[
        "architecture"
    ] != TC.architecture_config(args):
        raise ValueError("Checkpoint architecture metadata disagrees with args")
    return checkpoint, args


def _read_bank(data: bytes, observation_width: int):
    with np.load(io.BytesIO(data), allow_pickle=False) as bank:
        if "obs" not in bank or "mask" not in bank:
            raise ValueError("Verification bank must contain obs and mask")
        obs = np.asarray(bank["obs"], dtype=np.float32)
        mask = np.asarray(bank["mask"])
    if obs.ndim != 2 or obs.shape[0] == 0 or obs.shape[1] != observation_width:
        raise ValueError("Verification bank observation shape differs from the model")
    if mask.shape != (obs.shape[0], ACTION_MASK_SIZE):
        raise ValueError("Verification bank action mask shape differs")
    if not np.isfinite(obs).all() or not np.isin(mask, (0, 1)).all():
        raise ValueError(
            "Verification bank contains non-finite observations or non-binary masks"
        )
    return np.ascontiguousarray(obs), np.ascontiguousarray(mask, dtype=bool)


@contextmanager
def _fp32_context(device: str):
    if device not in ("cpu", "cuda"):
        raise ValueError("Verification device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA verification requested but CUDA is unavailable")
    old_threads = torch.get_num_threads()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device_type=device, enabled=False):
            yield
    finally:
        torch.set_num_threads(old_threads)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


@torch.no_grad()
def _outputs(model, obs, mask, batch_size: int):
    device = next(model.parameters()).device
    output = {"raw_logits": [], "value": [], "log_p": [], "mode": []}
    for start in range(0, len(obs), batch_size):
        x = torch.as_tensor(obs[start : start + batch_size], device=device)
        m = torch.as_tensor(mask[start : start + batch_size], device=device)
        logits, value = model._trunk(x)
        distribution = MaskedMultiCategorical(logits, m, model.gather, model.real)
        values = {
            "raw_logits": logits,
            "value": value,
            "log_p": distribution.log_p,
            "mode": distribution.mode(),
        }
        for name, tensor in values.items():
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Non-finite verification output: {name}")
            output[name].append(tensor.cpu().numpy())
    return {name: np.concatenate(parts, axis=0) for name, parts in output.items()}


def _check_hashes(directory: Path, manifest: dict) -> None:
    files = manifest.get("files", {})
    if not set(PAYLOAD_FILES).issubset(files):
        raise ValueError("Manifest omits required export files")
    if set(files) - {*PAYLOAD_FILES, "verification.json"}:
        raise ValueError("Manifest contains unsupported file entries")
    for name, expected in files.items():
        data = (directory / name).read_bytes()
        if _sha256(data) != expected["sha256"] or len(data) != expected["bytes"]:
            raise ValueError(f"Export hash mismatch: {name}")


def verify_export(
    directory: Path | str, *, device: str = "cpu", batch_size: int = 256
) -> dict:
    """Verify an export using its config and frozen reference bank, without mutation."""
    directory = Path(directory)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("export_format_version") != EXPORT_FORMAT_VERSION:
        raise ValueError("Unsupported export manifest version")
    _check_hashes(directory, manifest)
    config_bytes = (directory / "config.json").read_bytes()
    config = json.loads(config_bytes)
    if (
        config.get("export_format_version") != EXPORT_FORMAT_VERSION
        or config.get("inference_only") is not True
    ):
        raise ValueError("Configuration is not a supported inference export")
    if config["precision"] != INFERENCE_PRECISION:
        raise ValueError("Unsupported inference precision contract")
    tolerances = [config["verification"]["rtol"], config["verification"]["atol"]]
    if not np.isfinite(tolerances).all() or min(tolerances) < 0:
        raise ValueError("Invalid export verification tolerances")
    args = _resolved_args(config["args"])
    if config["args"] != args:
        raise ValueError(
            "Export args must explicitly specify resolved FP32 inference semantics"
        )
    fingerprint = TC.architecture_fingerprint(args)
    if (
        config["architecture"] != TC.architecture_config(args)
        or config["architecture_fingerprint"] != fingerprint
    ):
        raise ValueError("Export architecture metadata disagrees with args")
    if config["layout"] != layout_fingerprint():
        raise ValueError(
            "Export observation / action layout differs from this implementation"
        )
    config_hash = _sha256(config_bytes)
    checkpoint = torch.load(
        directory / "policy.pt", map_location="cpu", weights_only=True
    )
    if (
        checkpoint.get("inference_only") is not True
        or checkpoint.get("config_sha256") != config_hash
    ):
        raise ValueError("policy.pt is not bound to the inference configuration")
    if (
        checkpoint["args"] != args
        or checkpoint["architecture_fingerprint"] != fingerprint
        or checkpoint["architecture"] != config["architecture"]
        or checkpoint["layout"] != config["layout"]
        or checkpoint["inference_precision"] != INFERENCE_PRECISION
    ):
        raise ValueError("policy.pt configuration differs from config.json")
    with safe_open(
        directory / "policy.safetensors", framework="pt", device="cpu"
    ) as saved:
        metadata = saved.metadata()
    if (
        not metadata
        or metadata.get("config_sha256") != config_hash
        or metadata.get("architecture_fingerprint") != fingerprint
    ):
        raise ValueError("safetensors metadata differs from config.json")
    states = {
        "pt": checkpoint["model"],
        "safetensors": load_file(directory / "policy.safetensors", device="cpu"),
    }
    if set(states["pt"]) != set(states["safetensors"]):
        raise ValueError("Export formats contain different tensor names")
    actual_schema = {
        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        for name, tensor in states["pt"].items()
    }
    if config["state_schema"] != actual_schema:
        raise ValueError("Export tensor schema differs from config.json")
    for name, tensor in states["pt"].items():
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(f"Export tensor violates the FP32 contract: {name}")
        other = states["safetensors"][name]
        if tensor.dtype != other.dtype or not torch.equal(tensor, other):
            raise ValueError(f"Export formats contain different tensor values: {name}")
    with np.load(directory / "verification_reference.npz", allow_pickle=False) as ref:
        reference = {
            name: ref[name] for name in ("raw_logits", "value", "log_p", "mode")
        }
    reports = {}
    with _fp32_context(device):
        for name, state in states.items():
            model = _make_model(args, state, device)
            bank_bytes = (directory / "verification_bank.npz").read_bytes()
            obs, mask = _read_bank(bank_bytes, model.obs_dim)
            if (
                len(obs) != config["verification"]["states"]
                or _sha256(bank_bytes) != config["verification"]["bank_sha256"]
            ):
                raise ValueError("Verification bank differs from config.json")
            values = _outputs(model, obs, mask, batch_size)
            errors = {}
            for key, want in reference.items():
                actual = values[key]
                if actual.shape != want.shape:
                    raise ValueError(f"Reference shape differs: {name}/{key}")
                if key == "mode":
                    if not np.array_equal(actual, want):
                        raise ValueError(f"Deterministic actions differ: {name}")
                else:
                    if not np.isfinite(want).all():
                        raise ValueError(f"Non-finite reference output: {key}")
                    np.testing.assert_allclose(
                        actual,
                        want,
                        rtol=config["verification"]["rtol"],
                        atol=config["verification"]["atol"],
                        err_msg=f"{name}/{key}",
                    )
                    errors[key] = float(np.max(np.abs(actual - want)))
            reports[name] = {
                "states": len(obs),
                "max_absolute_errors": errors,
                "actions_equal": True,
            }
    return {
        "status": "passed",
        "pid": os.getpid(),
        "device": device,
        "precision": INFERENCE_PRECISION,
        "torch": str(torch.__version__),
        "architecture_fingerprint": fingerprint,
        "formats": reports,
    }


def export_policy(
    checkpoint_path: Path | str,
    output: Path | str,
    bank_path: Path | str,
    *,
    device: str = "cpu",
    batch_size: int = 256,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> dict:
    """Publish a directory only after its independent reload verification passes."""
    checkpoint_path, output, bank_path = map(Path, (checkpoint_path, output, bank_path))
    if batch_size <= 0 or not np.isfinite([rtol, atol]).all() or min(rtol, atol) < 0:
        raise ValueError("Invalid verification batch size or tolerances")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Export output must be absent or an empty directory")
    source_bytes, bank_bytes = checkpoint_path.read_bytes(), bank_path.read_bytes()
    checkpoint, args = _load_checkpoint(source_bytes)
    training_precision = {
        name: checkpoint["args"].get(name, default)
        for name, default in (
            ("amp", False),
            ("encoder_amp", False),
            ("amp_dtype", "fp16"),
        )
    }
    with _fp32_context(device):
        model = _make_model(args, checkpoint["model"], device)
        obs, mask = _read_bank(bank_bytes, model.obs_dim)
        reference = _outputs(model, obs, mask, batch_size)
        # clone each name separately: safetensors must retain both names of a
        # shared policy/value MLP without depending on shared-storage heuristics.
        state = {
            name: tensor.detach().cpu().contiguous().clone()
            for name, tensor in model.state_dict().items()
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.export-", dir=output.parent
    ) as tmp:
        staging = Path(tmp)
        config = {
            "export_format_version": EXPORT_FORMAT_VERSION,
            "checkpoint_format_version": TC.CHECKPOINT_FORMAT_VERSION,
            "inference_only": True,
            "implementation": "joker_env.fast_ppo.ActorCritic",
            "args": args,
            "architecture": TC.architecture_config(args),
            "architecture_fingerprint": TC.architecture_fingerprint(args),
            "layout": layout_fingerprint(),
            "engine_version": checkpoint.get("engine_version", "unknown"),
            "export_runtime_engine_version": engine_version(),
            "precision": INFERENCE_PRECISION,
            "training_precision": training_precision,
            "source_checkpoint": {
                "name": checkpoint_path.name,
                "sha256": _sha256(source_bytes),
                "bytes": len(source_bytes),
                "num_timesteps": int(checkpoint.get("num_timesteps", 0)),
            },
            "verification": {
                "bank_sha256": _sha256(bank_bytes),
                "states": len(obs),
                "batch_size": batch_size,
                "device": device,
                "rtol": rtol,
                "atol": atol,
                "reference_pid": os.getpid(),
                "scope": "fixed-bank serialization equivalence",
            },
            "state_schema": {
                name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                for name, tensor in state.items()
            },
        }
        _write_json(staging / "config.json", config)
        config_hash = _sha256((staging / "config.json").read_bytes())
        policy = {
            key: config[key]
            for key in (
                "args",
                "architecture",
                "architecture_fingerprint",
                "layout",
                "engine_version",
                "checkpoint_format_version",
                "export_format_version",
                "inference_only",
            )
        }
        policy.update(
            model=state,
            config_sha256=config_hash,
            num_timesteps=int(checkpoint.get("num_timesteps", 0)),
            reward_config=checkpoint.get("reward_config"),
            inference_precision=INFERENCE_PRECISION,
            source_checkpoint_sha256=_sha256(source_bytes),
        )
        torch.save(policy, staging / "policy.pt")
        save_file(
            state,
            staging / "policy.safetensors",
            metadata={
                "format": "pt",
                "config_sha256": config_hash,
                "architecture_fingerprint": config["architecture_fingerprint"],
            },
        )
        (staging / "verification_bank.npz").write_bytes(bank_bytes)
        np.savez(staging / "verification_reference.npz", **reference)
        manifest = {
            "export_format_version": EXPORT_FORMAT_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "verification_status": "pending",
            "files": {
                name: {
                    "sha256": _sha256((staging / name).read_bytes()),
                    "bytes": (staging / name).stat().st_size,
                }
                for name in PAYLOAD_FILES
            },
        }
        _write_json(staging / "manifest.json", manifest)
        module_file = Path(sys.modules[ActorCritic.__module__].__file__).resolve()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(module_file.parents[1]) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--verify-export",
                str(staging.resolve()),
                "--device",
                device,
                "--batch-size",
                str(batch_size),
            ],
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
        )
        if result.returncode:
            raise RuntimeError(
                "Independent export verification failed:\n"
                + result.stdout
                + result.stderr
            )
        verification = json.loads(result.stdout)
        if (
            verification.get("status") != "passed"
            or verification.get("pid") == os.getpid()
        ):
            raise RuntimeError(
                "Independent verifier did not report a successful separate process"
            )
        _write_json(staging / "verification.json", verification)
        data = (staging / "verification.json").read_bytes()
        manifest["files"]["verification.json"] = {
            "sha256": _sha256(data),
            "bytes": len(data),
        }
        manifest["verification_status"] = "passed"
        _write_json(staging / "manifest.json", manifest)
        if output.exists():
            output.rmdir()  # Fails if another process has added a file meanwhile.
        os.replace(staging, output)
    return {
        "output": str(output.resolve()),
        "manifest_sha256": _sha256((output / "manifest.json").read_bytes()),
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--verify-export", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.verify_export:
        if args.checkpoint or args.out or args.bank:
            parser.error("--verify-export cannot be combined with export inputs")
        result = verify_export(
            args.verify_export, device=args.device, batch_size=args.batch_size
        )
    else:
        if not all((args.checkpoint, args.out, args.bank)):
            parser.error("Export requires --checkpoint, --out and --bank")
        result = export_policy(
            args.checkpoint,
            args.out,
            args.bank,
            device=args.device,
            batch_size=args.batch_size,
            rtol=args.rtol,
            atol=args.atol,
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
