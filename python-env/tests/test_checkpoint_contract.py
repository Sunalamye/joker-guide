"""Strict training/warm-start contracts and independently reloaded inference exports."""

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from joker_env.fast_ppo import ActorCritic, engine_version, layout_fingerprint
from joker_env import training_contract as TC
from joker_env.obs_layout import ACTION_MASK_SIZE, COMPACT_OFFSETS, FIELD_OFFSETS
from joker_env.obs_schema import COMPACT_SIZE, FULL_SIZE, SCHEMA

SCRIPT = Path(
    os.environ.get(
        "JOKER_EXPORT_SCRIPT",
        str(Path(__file__).resolve().parents[2] / "scripts" / "export_policy.py"),
    )
)
spec = importlib.util.spec_from_file_location("export_policy_contract_test", SCRIPT)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_workload():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _args(**changes):
    return {
        **TC.MODEL_DEFAULTS,
        "net_arch": [16, 8],
        "compact_obs": True,
        "align_dims": 0,
        **changes,
    }


def _bank(compact=True):
    # Diverse entity positions, including real hidden slots and empty states.
    obs = torch.zeros(5, COMPACT_SIZE)
    for row, name, value, col in (
        (1, "hand0.rank", 7, 0),
        (1, "hand0.suit", 2, 0),
        (1, "hand1.card", 1, 3),
        (1, "joker0.id", 1, 0),
        (1, "joker1.flags", 1, 0),
        (1, "shop0.joker", 2, 0),
        (1, "shop2.consumable", 52, 0),
        (1, "pack4.joker", 150, 0),
        (1, "consumable1.id", 15, 0),
        (2, "joker7.id", 150, 0),
        (2, "shop3.rank", 13, 0),
        (2, "shop3.suit", 4, 0),
        (3, "hand4.rank", 1, 0),
        (3, "hand4.suit", 3, 0),
        (3, "pack0.consumable", 3, 0),
        (4, "scalars", 0.25, 0),
        (4, "consumable3.id", 1, 0),
    ):
        obs[row, COMPACT_OFFSETS[name][0] + col] = value
    if not compact:
        full = torch.zeros(len(obs), FULL_SIZE)
        for name, kind, width, _ in SCHEMA:
            start, cstart = FIELD_OFFSETS[name][0], COMPACT_OFFSETS[name][0]
            if kind == "dense":
                full[:, start : start + width] = obs[:, cstart : cstart + width]
            else:
                full[:, start : start + width] = F.one_hot(
                    obs[:, cstart].long(), width + 1
                )[:, 1:]
        obs = full
    mask = np.ones((len(obs), ACTION_MASK_SIZE), dtype=bool)
    mask[1, ::2] = False
    mask[2] = False  # Inactive heads use the model's specified fallback.
    mask[3, 1::3] = False
    return obs.numpy(), mask


def _checkpoint(tmp_path, args=None, *, save=True):
    args = _args() if args is None else args
    with torch.random.fork_rng():
        torch.manual_seed(721)
        model = ActorCritic.from_checkpoint_args(args, args["compact_obs"])
    if model.popart is not None:
        model.popart.mu.fill_(3.0)
        model.popart.nu.fill_(25.0)
    checkpoint = {
        "model": model.state_dict(),
        "args": args,
        "engine_version": engine_version(),
        "layout": layout_fingerprint(),
        "architecture": TC.architecture_config(args),
        "architecture_fingerprint": TC.architecture_fingerprint(args),
        "checkpoint_format_version": TC.CHECKPOINT_FORMAT_VERSION,
        "num_timesteps": 789,
        "reward_config": '{"win": 10, "loss": -1}',
        "optim": {"do_not_export": torch.tensor(1.0)},
        "reward_norm": {"do_not_export": 1.0},
        "training_state": {"rng": TC.rng_state()},
    }
    path, bank_path = tmp_path / "training.pt", tmp_path / "bank.npz"
    obs, mask = _bank(args["compact_obs"])
    if save:
        torch.save(checkpoint, path)
        np.savez(bank_path, obs=obs, mask=mask)
    return path, bank_path, checkpoint, model


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"compact_obs": False, "value_mode": "symlog", "activation": "relu"},
        {"deep_sets": True, "embed_small": True, "value_mode": "hlgauss"},
        {"entity_attention": True, "align_dims": 64, "value_mode": "popart"},
        {
            "entity_attention": True,
            "entity_mask": True,
            "entity_hand_pool": True,
            "entity_cross": True,
            "entity_direct": True,
            "pointer_head": True,
            "aux_score_coef": 0.1,
            "aux_blind_coef": 0.1,
            "hazard_coef": 0.05,
            "shared_trunk": True,
            "activation": "silu",
            "amp": True,
            "encoder_amp": True,
            "amp_dtype": "bf16",
        },
    ],
    ids=["mlp", "full-symlog", "deepsets-hlgauss", "entity-popart", "all-flags"],
)
def test_export_roundtrip_in_clean_process_and_fp32_contract(tmp_path, changes):
    args = _args(**changes)
    checkpoint, bank, original, model = _checkpoint(tmp_path, args)
    target = tmp_path / "published"
    result = export.export_policy(checkpoint, target, bank, batch_size=2)
    assert result["verification"]["pid"] != os.getpid()
    assert result["verification"]["status"] == "passed"
    assert result["verification"]["precision"] == export.INFERENCE_PRECISION
    assert set(result["verification"]["formats"]) == {"pt", "safetensors"}
    for report in result["verification"]["formats"].values():
        assert report["states"] == 5 and report["actions_equal"]
        assert all(error == 0.0 for error in report["max_absolute_errors"].values())
    config = json.loads((target / "config.json").read_text())
    assert config["args"]["amp"] is False
    assert config["args"]["encoder_amp"] is False
    for name in export.BOOL_MODEL_FLAGS:
        assert config["args"][name] == args.get(name, False)
    assert config["training_precision"]["amp"] == args.get("amp", False)
    assert (
        config["source_checkpoint"]["sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    )
    assert (target / "verification_bank.npz").read_bytes() == bank.read_bytes()
    pt = torch.load(target / "policy.pt", weights_only=True)
    st = load_file(target / "policy.safetensors")
    assert pt["inference_only"] is True
    assert not {"optim", "reward_norm", "training_state"} & pt.keys()
    assert set(pt["model"]) == set(st) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(st[name], tensor, rtol=0, atol=0)
        torch.testing.assert_close(pt["model"][name], tensor, rtol=0, atol=0)
    if args["shared_trunk"]:
        assert st["pi_net.0.weight"].data_ptr() != st["vf_net.0.weight"].data_ptr()
        reloaded = export._make_model(config["args"], st)
        assert reloaded.pi_net is reloaded.vf_net
    with pytest.raises(ValueError, match="Inference exports cannot resume"):
        TC.validate_resume(pt, args, original["reward_config"])
    # The export is self-contained; subsequent validation cannot read training files.
    checkpoint.unlink()
    bank.unlink()
    rerun = export.verify_export(target, batch_size=2)
    assert rerun["status"] == "passed"
    assert (
        hashlib.sha256((target / "manifest.json").read_bytes()).hexdigest()
        == result["manifest_sha256"]
    )


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_export_rejects_nonfinite_weights_before_publishing(tmp_path, nonfinite):
    checkpoint, bank, state, _ = _checkpoint(tmp_path)
    state["model"]["action_head.weight"][0, 0] = nonfinite
    torch.save(state, checkpoint)
    target = tmp_path / "must_not_publish"
    with pytest.raises(ValueError, match="Non-finite model tensor"):
        export.export_policy(checkpoint, target, bank)
    assert not target.exists()


def test_nonfinite_auxiliary_weights_are_rejected_even_if_inference_unused(tmp_path):
    _, _, checkpoint, _ = _checkpoint(tmp_path, _args(aux_blind_coef=0.1), save=False)
    checkpoint["model"]["blind_head.weight"][0, 0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite model tensor: blind_head.weight"):
        export._make_model(
            export._resolved_args(checkpoint["args"]), checkpoint["model"]
        )


def test_conflicting_shared_trunk_tensors_are_rejected(tmp_path):
    _, _, state, _ = _checkpoint(tmp_path, _args(shared_trunk=True), save=False)
    state["model"]["vf_net.0.weight"] = state["model"]["vf_net.0.weight"].clone()
    state["model"]["vf_net.0.weight"][0, 0] += 1.0
    with pytest.raises(ValueError, match="Conflicting shared tensors"):
        export._make_model(export._resolved_args(state["args"]), state["model"])


@pytest.mark.parametrize("mutation", ["missing", "unexpected", "shape"])
def test_export_strict_state_loading_without_partial_fallback(tmp_path, mutation):
    _, _, state, _ = _checkpoint(tmp_path, save=False)
    weights = state["model"]
    if mutation == "missing":
        weights.pop("encoder.emb.joker.weight")
    elif mutation == "unexpected":
        weights["undocumented_encoder.weight"] = torch.zeros(1)
    else:
        weights["pi_net.0.weight"] = weights["pi_net.0.weight"][:, :-1]
    with pytest.raises(ValueError, match="Model state (keys|shape) differ"):
        export._make_model(export._resolved_args(state["args"]), weights)


def test_same_shaped_architecture_flag_cannot_be_silently_ignored(
    tmp_path, monkeypatch
):
    args = _args(entity_attention=True, entity_mask=True, entity_cross=True)
    _, _, state, _ = _checkpoint(tmp_path, args, save=False)
    original = ActorCritic.from_checkpoint_args

    def ignore_cross(cls, settings, compact):
        return original({**settings, "entity_cross": False}, compact)

    monkeypatch.setattr(ActorCritic, "from_checkpoint_args", classmethod(ignore_cross))
    with pytest.raises(ValueError, match="ignored entity_cross"):
        export._make_model(export._resolved_args(args), state["model"])


@pytest.mark.parametrize(
    "mutation",
    ["obs-width", "obs-empty", "obs-nan", "mask-width", "mask-fraction"],
)
def test_verification_bank_rejects_invalid_observations_and_masks(mutation):
    obs, mask = _bank()
    if mutation == "obs-width":
        obs = obs[:, :-1]
    elif mutation == "obs-empty":
        obs, mask = obs[:0], mask[:0]
    elif mutation == "obs-nan":
        obs[0, 0] = np.nan
    elif mutation == "mask-width":
        mask = mask[:, :-1]
    else:
        mask = mask.astype(np.float32)
        mask[0, 0] = 0.5
    payload = io.BytesIO()
    np.savez(payload, obs=obs, mask=mask)
    with pytest.raises(ValueError, match="Verification bank"):
        export._read_bank(payload.getvalue(), COMPACT_SIZE)


def test_export_preserves_existing_output(tmp_path):
    checkpoint, bank, _, _ = _checkpoint(tmp_path)
    out = tmp_path / "already-exists"
    out.mkdir()
    marker = out / "user-file.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        export.export_policy(checkpoint, out, bank)
    assert marker.read_text() == "keep"


def test_child_verification_failure_does_not_publish(tmp_path, monkeypatch):
    checkpoint, bank, _, _ = _checkpoint(tmp_path)
    target = tmp_path / "rejected"
    monkeypatch.setattr(
        export.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 1, json.dumps({"status": "passed", "pid": -1}), "reload failed"
        ),
    )
    with pytest.raises(RuntimeError, match="Independent export verification failed"):
        export.export_policy(checkpoint, target, bank)
    assert not target.exists()
    assert not list(tmp_path.glob(".rejected.export-*"))


def test_verifier_must_be_a_separate_process(tmp_path, monkeypatch):
    checkpoint, bank, _, _ = _checkpoint(tmp_path)
    target = tmp_path / "same-process-rejected"
    monkeypatch.setattr(
        export.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 0, json.dumps({"status": "passed", "pid": os.getpid()}), ""
        ),
    )
    with pytest.raises(RuntimeError, match="successful separate process"):
        export.export_policy(checkpoint, target, bank)
    assert not target.exists()


def test_cuda_request_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        with export._fp32_context("cuda"):
            pytest.fail("Must not execute verification on a fallback device")


def test_fp32_verification_disables_ambient_autocast_and_restores_settings():
    old_threads = torch.get_num_threads()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with export._fp32_context("cpu"):
            result = torch.nn.functional.linear(torch.ones(2, 3), torch.ones(4, 3))
            assert result.dtype == torch.float32
            assert not torch.backends.cuda.matmul.allow_tf32
            assert not torch.backends.cudnn.allow_tf32
        result = torch.nn.functional.linear(torch.ones(2, 3), torch.ones(4, 3))
        assert result.dtype == torch.bfloat16
    assert torch.get_num_threads() == old_threads
    assert torch.backends.cuda.matmul.allow_tf32 == old_tf32
    assert torch.backends.cudnn.allow_tf32 == old_cudnn_tf32


def test_export_hash_validation_detects_modified_payload(tmp_path):
    checkpoint, bank, _, _ = _checkpoint(tmp_path)
    out = tmp_path / "tamper-test"
    export.export_policy(checkpoint, out, bank)
    # A harmless JSON whitespace change remains loadable; only the checksum
    # detects it. This avoids counting a malformed-file parser error as success.
    with (out / "verification.json").open("ab") as handle:
        handle.write(b"  ")
    with pytest.raises(ValueError, match="Export hash mismatch: verification.json"):
        export.verify_export(out)


def _refresh_hash(out, name):
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    data = (out / name).read_bytes()
    manifest["files"][name] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }
    manifest_path.write_text(json.dumps(manifest))


def test_reference_values_are_actually_compared_after_reload(tmp_path):
    checkpoint, bank, _, _ = _checkpoint(tmp_path)
    out = tmp_path / "reference-test"
    export.export_policy(checkpoint, out, bank)
    path = out / "verification_reference.npz"
    with np.load(path) as data:
        changed = {key: data[key] for key in data.files}
    changed["value"] = changed["value"] + 1.0
    np.savez(path, **changed)
    _refresh_hash(out, path.name)
    with pytest.raises(AssertionError, match="pt/value"):
        export.verify_export(out)


def test_formats_must_agree_on_auxiliary_tensors_unused_by_policy(tmp_path):
    checkpoint, bank, _, _ = _checkpoint(tmp_path, _args(aux_blind_coef=0.1))
    out = tmp_path / "formats-test"
    export.export_policy(checkpoint, out, bank)
    path = out / "policy.safetensors"
    with safe_open(path, framework="pt") as saved:
        metadata = saved.metadata()
    state = load_file(path)
    state["blind_head.weight"][0, 0] += 0.5
    save_file(state, path, metadata=metadata)
    _refresh_hash(out, path.name)
    with pytest.raises(ValueError, match="different tensor values: blind_head.weight"):
        export.verify_export(out)


@pytest.mark.parametrize(
    "flag",
    [
        "entity_mask",
        "entity_hand_pool",
        "entity_cross",
        "entity_direct",
        "pointer_head",
    ],
)
def test_architecture_fingerprint_covers_same_shape_options(flag):
    before = _args(entity_attention=True)
    assert TC.architecture_fingerprint(before) != TC.architecture_fingerprint(
        {**before, flag: True}
    )


@pytest.mark.parametrize(
    "change",
    [
        {"entity_mask": True},
        {"entity_cross": True},
        {"pointer_head": True},
        {"amp": True},
        {"encoder_amp": True},
        {"amp_dtype": "bf16"},
        {"auto_forced": True},
        {"smart_tarot": True},
        {"disable_action_types": [2]},
        {"n_envs": 8},
        {"n_steps": 16},
        {"aux_score_coef": 0.2},
        {"aux_blind_coef": 0.2},
        {"aux_max_age": 3},
    ],
)
def test_resume_rejects_learning_and_semantic_changes(change):
    args = _args(entity_attention=True, aux_score_coef=0.1, aux_blind_coef=0.1)
    checkpoint = {"args": args, "reward_config": '{"win": 1}'}
    with pytest.raises(ValueError, match="Resume configuration differs"):
        TC.validate_resume(checkpoint, {**args, **change}, '{"win": 1}')


def test_resume_compares_reward_contents_and_allows_output_path_change():
    args = _args(disable_action_types=[1, 3], out="old")
    checkpoint = {"args": args, "reward_config": '{"win": 1, "loss": -1}'}
    TC.validate_resume(
        checkpoint,
        {**args, "out": "new", "disable_action_types": [3, 1, 3]},
        '{"loss": -1, "win": 1}',
    )
    with pytest.raises(ValueError, match="reward_config contents"):
        TC.validate_resume(checkpoint, args, '{"loss": -1, "win": 2}')


def test_positive_aux_weight_change_preserves_architecture_but_is_not_resume():
    before, after = _args(aux_score_coef=0.1), _args(aux_score_coef=0.2)
    assert TC.architecture_fingerprint(before) == TC.architecture_fingerprint(after)
    with pytest.raises(ValueError, match="aux_score_coef"):
        TC.validate_resume({"args": before}, after, None)


def test_warm_start_auxiliary_and_value_reinitialization_is_explicit():
    before = ActorCritic.from_checkpoint_args(_args(), True)
    after = ActorCritic.from_checkpoint_args(
        _args(aux_score_coef=0.1, aux_blind_coef=0.1, value_mode="hlgauss"), True
    )
    policy_before = after.action_head.weight.detach().clone()
    report = TC.load_warm_start(after, before.state_dict())
    assert set(report["reinitialized"]) == {
        "score_head.weight",
        "score_head.bias",
        "blind_head.weight",
        "blind_head.bias",
        "value_head.weight",
        "value_head.bias",
    }
    assert set(report["dropped"]) == {"value_head.weight", "value_head.bias"}
    assert not torch.equal(policy_before, after.action_head.weight)
    torch.testing.assert_close(after.action_head.weight, before.action_head.weight)
    torch.testing.assert_close(
        after.encoder.emb["joker"].weight, before.encoder.emb["joker"].weight
    )


@pytest.mark.parametrize(
    "source_mode,target_mode", [("mse", "popart"), ("popart", "mse")]
)
def test_warm_start_popart_buffers_change_explicitly_without_resetting_encoder(
    source_mode, target_mode
):
    before = ActorCritic.from_checkpoint_args(
        _args(shared_trunk=True, value_mode=source_mode), True
    )
    after = ActorCritic.from_checkpoint_args(
        _args(shared_trunk=True, value_mode=target_mode), True
    )
    if before.popart is not None:
        before.popart.mu.fill_(3.0)
        before.popart.nu.fill_(25.0)
    report = TC.load_warm_start(after, before.state_dict())
    changed = {"popart.mu", "popart.nu"}
    if after.popart is not None:
        assert set(report["reinitialized"]) == changed
        assert report["dropped"] == []
        assert after.popart.mu.item() == 0.0
        assert after.popart.nu.item() == 1.0
    else:
        assert set(report["dropped"]) == changed
        assert report["reinitialized"] == []
    assert after.pi_net is after.vf_net
    for name, tensor in before.encoder.state_dict().items():
        torch.testing.assert_close(
            after.encoder.state_dict()[name], tensor, rtol=0, atol=0
        )
    for name, tensor in before.pi_net.state_dict().items():
        torch.testing.assert_close(
            after.pi_net.state_dict()[name], tensor, rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "removed", ["encoder.emb.joker.weight", "action_head.weight", "pi_net.0.weight"]
)
def test_warm_start_does_not_hide_missing_policy_weights(removed):
    model = ActorCritic.from_checkpoint_args(_args(), True)
    state = model.state_dict()
    state.pop(removed)
    with pytest.raises(ValueError, match="Unsupported warm-start parameter changes"):
        TC.load_warm_start(model, state)


def test_warm_start_does_not_silently_invent_pointer_parameters():
    base = _args(entity_attention=True, entity_mask=True)
    old = ActorCritic.from_checkpoint_args(base, True)
    new = ActorCritic.from_checkpoint_args({**base, "pointer_head": True}, True)
    with pytest.raises(ValueError, match="pointer_queries"):
        TC.load_warm_start(new, old.state_dict())


def test_rng_resume_repeats_python_numpy_and_torch_draws():
    before = TC.rng_state()
    try:
        random.seed(42)
        np.random.seed(51)
        torch.manual_seed(62)
        saved = TC.rng_state()
        expected = (random.random(), np.random.random(4), torch.rand(4))
        TC.restore_rng(saved)
        actual = (random.random(), np.random.random(4), torch.rand(4))
        assert expected[0] == actual[0]
        np.testing.assert_array_equal(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)
    finally:
        TC.restore_rng(before)
