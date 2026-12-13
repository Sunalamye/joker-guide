"""fast_ppo 與 SB3 MaskablePPO / 既有元件的數值對拍"""
import numpy as np
import pytest

from joker_env.obs_schema import ACTION_TYPE_COUNT, HAND_SIZE  # noqa: E402
import torch
from hypothesis import given, settings, strategies as st

from joker_env.env import ACTION_MASK_SIZE, ACTION_PARAM_SIZES, TOTAL_OBS_SIZE, _parse_action, _split_observation
from joker_env.fast_ppo import ActorCritic, Encoder, MaskedMultiCategorical, RewardNormalizer, actions_to_type_id

settings.register_profile("parity", max_examples=60, deadline=None)
settings.load_profile("parity")


@given(st.integers(0, 2**31 - 1))
def test_masked_multicategorical_matches_sb3(seed):
    from sb3_contrib.common.maskable.distributions import MaskableMultiCategoricalDistribution

    g = torch.Generator().manual_seed(seed)
    B = 16
    logits = torch.randn(B, ACTION_MASK_SIZE, generator=g) * 3
    mask = torch.rand(B, ACTION_MASK_SIZE, generator=g) > 0.4
    mask[0] = False  # 全遮的列
    ref = MaskableMultiCategoricalDistribution(list(ACTION_PARAM_SIZES)).proba_distribution(logits)
    ref.apply_masking(mask.numpy())
    model = ActorCritic([8])
    ours = MaskedMultiCategorical.from_flat_logits(logits, mask, model.gather, model.real)
    acts = ours.sample()
    assert acts.shape == (B, len(ACTION_PARAM_SIZES))
    assert torch.allclose(ours.log_prob_heads(acts).sum(-1), ref.log_prob(acts), atol=1e-4)
    assert torch.allclose(ours.entropy_heads().sum(-1), ref.entropy(), atol=1e-3)
    # 取樣必落在合法選項（有合法選項的頭）
    offs = np.cumsum([0] + list(ACTION_PARAM_SIZES))
    for h in range(len(ACTION_PARAM_SIZES)):
        legal_any = mask[:, offs[h] : offs[h + 1]].any(-1)
        picked = mask[torch.arange(B), offs[h] + acts[:, h]]
        assert bool((picked | ~legal_any).all())


def test_encoder_matches_sb3_feature_extractor():
    from joker_env.env import dict_observation_space
    from joker_env.train_sb3 import JokerFeaturesExtractor

    from joker_env.obs_layout import FIELD_OFFSETS
    from joker_env.obs_schema import SCHEMA

    rng = np.random.default_rng(0)
    flat = np.zeros((4, TOTAL_OBS_SIZE), dtype=np.float32)
    for name, kind, w, _ in SCHEMA:  # 合法觀測：dense 隨機，id 欄位空或 one-hot
        o, _ = FIELD_OFFSETS[name]
        for i in range(4):
            if kind == "dense":
                flat[i, o : o + w] = rng.random(w)
            elif rng.random() < 0.5:
                flat[i, o + rng.integers(w)] = 1.0
    dicts = [_split_observation(f) for f in flat]
    batch = {k: torch.as_tensor(np.stack([d[k] for d in dicts])) for k in dicts[0]}
    ref = JokerFeaturesExtractor(dict_observation_space())
    ours = Encoder()
    ours.load_state_dict(ref.encoder.state_dict())
    assert ours.out_dim == ref.features_dim
    assert torch.allclose(ours(torch.as_tensor(flat)), ref(batch), atol=1e-6)


@given(st.lists(st.lists(st.integers(0, max(ACTION_PARAM_SIZES) - 1), min_size=len(ACTION_PARAM_SIZES), max_size=len(ACTION_PARAM_SIZES)),
                min_size=1, max_size=32))
def test_vectorized_action_parse_matches_reference(rows):
    acts = np.array(rows, dtype=np.int64) % np.array(ACTION_PARAM_SIZES)
    at, aid = actions_to_type_id(acts)
    for i, row in enumerate(acts):
        assert (at[i], aid[i]) == _parse_action(row)


def test_reward_normalizer_matches_vecnormalize():
    from stable_baselines3.common.running_mean_std import RunningMeanStd

    rng = np.random.default_rng(1)
    rn = RewardNormalizer(8, 0.99)
    rms = RunningMeanStd(shape=())
    ret = np.zeros(8)
    for _ in range(200):
        r = rng.normal(size=8)
        d = rng.random(8) < 0.05
        ours = rn(r, d)
        ret = ret * 0.99 + r
        rms.update(ret)
        ref = np.clip(r / np.sqrt(rms.var + 1e-8), -10, 10)
        ret[d] = 0
        assert np.allclose(ours, ref, atol=1e-5)


def test_weight_gather_head_equals_activation_gather():
    torch.manual_seed(0)
    model = ActorCritic([64])
    obs = (torch.rand(8, TOTAL_OBS_SIZE) > 0.97).float()
    padded, _ = model._trunk(obs)
    f = model.encoder(obs)
    logits_flat = model.action_head(model.pi_net(f))
    pad = torch.zeros(8, 1)
    ref = torch.cat([logits_flat, pad], 1)[:, model.gather]
    assert torch.allclose(padded, ref, atol=1e-6)


def test_compact_encoder_matches_full_encoder_on_real_states():
    """B4：同 seed 的完整 / 緊湊環境走相同動作，Encoder 特徵逐位元相同"""
    import pytest

    joker_core = pytest.importorskip("joker_core")
    from joker_env.fast_ppo import COMPACT_OBS_SIZE, CompactEncoder, RustBatchEnv

    assert joker_core.COMPACT_OBS_SIZE == COMPACT_OBS_SIZE
    n = 48
    full = RustBatchEnv(n, seed=5)
    comp = RustBatchEnv(n, seed=5, compact=True)
    of, mf = full.reset()
    oc, mc = comp.reset()
    enc_f, enc_c = Encoder(), CompactEncoder()
    enc_c.load_state_dict(enc_f.state_dict())
    rng = np.random.default_rng(0)
    for _ in range(150):
        np.testing.assert_array_equal(mf, mc)
        assert oc.shape[1] == COMPACT_OBS_SIZE
        with torch.no_grad():
            assert torch.equal(enc_f(torch.as_tensor(of)), enc_c(torch.as_tensor(oc)))
        acts = np.zeros((n, len(ACTION_PARAM_SIZES)), dtype=np.int64)
        for i in range(n):
            acts[i, 0] = rng.choice(np.flatnonzero(mf[i, :ACTION_TYPE_COUNT]))
        acts[:, 1 : 1 + HAND_SIZE] = rng.integers(0, 2, (n, HAND_SIZE))
        of, mf, rf, *_ = full.step(acts)
        oc, mc, rc, *_ = comp.step(acts)
        np.testing.assert_array_equal(rf, rc)


def test_zero_copy_path_matches_allocating_path():
    import pytest

    pytest.importorskip("joker_core")
    from joker_env.fast_ppo import RustBatchEnv

    n = 32
    a_env = RustBatchEnv(n, seed=9, compact=True)
    b_env = RustBatchEnv(n, seed=9, compact=True, zero_copy=True)
    oa, ma = a_env.reset()
    ob, mb = b_env.reset()
    rng = np.random.default_rng(1)
    for _ in range(200):
        np.testing.assert_array_equal(oa, ob.numpy())
        np.testing.assert_array_equal(ma, mb.numpy())
        acts = np.zeros((n, len(ACTION_PARAM_SIZES)), dtype=np.int64)
        for i in range(n):
            acts[i, 0] = rng.choice(np.flatnonzero(ma[i, :ACTION_TYPE_COUNT]))
        acts[:, 1 : 1 + HAND_SIZE] = rng.integers(0, 2, (n, HAND_SIZE))
        oa, ma, ra, ta, ua, fa, toa = a_env.step(acts)
        ob, mb, rb, tb, ub, fb, tob = b_env.step(acts)
        np.testing.assert_array_equal(ra, rb)
        np.testing.assert_array_equal(ta, tb)
        assert fa == fb


@given(st.lists(st.lists(st.integers(0, max(ACTION_PARAM_SIZES) - 1), min_size=len(ACTION_PARAM_SIZES), max_size=len(ACTION_PARAM_SIZES)),
                min_size=1, max_size=64))
def test_gpu_action_packing_matches_numpy(rows):
    from joker_env.fast_ppo import pack_actions_torch

    acts = np.array(rows, dtype=np.int64) % np.array(ACTION_PARAM_SIZES)
    at, aid = actions_to_type_id(acts)
    packed = pack_actions_torch(torch.as_tensor(acts)).numpy()
    np.testing.assert_array_equal(packed[:, 0], at)
    np.testing.assert_array_equal(packed[:, 1], aid)


def test_collect_episodes_is_unbiased_per_env():
    """評估局收集：每個環境恰好貢獻 quota 局，不會因為短局先結束而被多算"""
    from joker_env.fast_ppo import collect_episodes

    n, quota = 4, 3
    lengths = [1, 1, 5, 9]  # env 0/1 很快結束，env 3 很慢
    clock = {"t": 0}

    def step_fn(obs, mask):
        clock["t"] += 1
        fin = [{"env": k, "len": lengths[k], "ret": float(k)} for k in range(n) if clock["t"] % lengths[k] == 0]
        return obs, mask, fin

    res = collect_episodes(step_fn, None, None, n * quota, n)
    assert len(res) == n * quota
    assert sorted(e["env"] for e in res) == sorted(list(range(n)) * quota)


def test_checkpoints_from_another_engine_release_are_refused(monkeypatch):
    import pytest

    from joker_env import fast_ppo

    monkeypatch.setattr(fast_ppo, "engine_version", lambda: "0.3.0")
    fast_ppo.check_engine_compatible({"engine_version": "0.3.2"}, "resume")
    for old in ("0.2.0-audit.8", "unknown"):
        with pytest.raises(SystemExit):
            fast_ppo.check_engine_compatible({"engine_version": old}, "resume")
    with pytest.raises(SystemExit):
        fast_ppo.check_engine_compatible({}, "eval")
    # 有版面指紋時以指紋為準（gRPC 後端、版本未知也能續訓）
    fast_ppo.check_engine_compatible({"engine_version": "unknown", "layout": fast_ppo.layout_fingerprint()}, "resume")
    with pytest.raises(SystemExit):
        fast_ppo.check_engine_compatible({"engine_version": "0.3.0", "layout": "0" * 16}, "resume")


def test_engine_version_without_joker_core(monkeypatch):
    import builtins

    from joker_env import fast_ppo
    from joker_env.obs_schema import ENGINE_VERSION

    real = builtins.__import__

    def no_core(name, *a, **k):
        if name == "joker_core":
            raise ImportError
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_core)
    assert fast_ppo.engine_version() == ENGINE_VERSION != "unknown"


@pytest.mark.parametrize("shared", [False, True])
def test_policy_only_and_value_only_paths_equal_the_full_forward(shared):
    """只算 policy、只算 value 的兩條路徑必須與完整 forward 逐位元相同"""
    torch.manual_seed(1)
    model = ActorCritic([64, 32], shared_trunk=shared)
    obs = (torch.rand(16, TOTAL_OBS_SIZE) > 0.97).float()
    mask = torch.rand(16, ACTION_MASK_SIZE) > 0.3
    with torch.no_grad():
        dist, value = model(obs, mask)
        assert torch.equal(model.policy(obs, mask).log_p, dist.log_p)
        assert torch.equal(model.policy(obs, mask).active, dist.active)
        assert torch.equal(model.value(obs), value)


import subprocess  # noqa: E402
import sys  # noqa: E402


@pytest.mark.parametrize("double_buffer,shared", [(False, False), (True, False), (True, True)])
def test_fast_ppo_trains_on_cpu(tmp_path, double_buffer, shared):
    """整個訓練迴圈（rollout → GAE → 更新 → 存檔）在 CPU 上跑得完"""
    pytest.importorskip("joker_core")
    cmd = [sys.executable, "-m", "joker_env.fast_ppo", "--backend", "pyo3", "--n-envs", "8", "--n-steps", "4",
           "--batch-size", "16", "--n-epochs", "2", "--net-arch", "32", "32", "--timesteps", "64",
           "--out", str(tmp_path)]
    if double_buffer:
        cmd += ["--double-buffer", "--compact-obs", "--zero-copy"]
    if shared:
        cmd += ["--shared-trunk"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    ck = torch.load(tmp_path / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert ck["num_timesteps"] == 64
    m = ActorCritic.from_checkpoint_args(ck["args"], compact=double_buffer)
    m.load_state_dict(ck["model"])
    assert m.shared_trunk == shared and (m.vf_net is m.pi_net) == shared


def test_shared_trunk_has_one_mlp():
    sep, sh = ActorCritic([64, 32]), ActorCritic([64, 32], shared_trunk=True)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    mlp = sum(p.numel() for p in sep.vf_net.parameters())
    assert n(sep) - n(sh) == mlp


def test_align_dims_keeps_the_function_and_loads_both_ways():
    """--align-dims：同一個 seed 的初始權重與不對齊時相同（補的欄是 0），輸出相同；兩種 checkpoint 可以互相載入"""
    from joker_env.fast_ppo import ActorCritic

    torch.manual_seed(3)
    m0 = ActorCritic([64, 32], compact=True)
    torch.manual_seed(3)
    m1 = ActorCritic([64, 32], compact=True, align=64)
    assert m1.encoder.out_dim % 64 == 0 and m1.pi_net[0].in_features == m1.encoder.out_dim
    real = m0.pi_net[0].in_features
    assert torch.equal(m1.pi_net[0].weight[:, :real], m0.pi_net[0].weight)
    assert not m1.pi_net[0].weight[:, real:].any()
    x = torch.randint(0, 3, (16, m0.obs_dim)).float()
    mask = torch.ones(16, ACTION_MASK_SIZE, dtype=torch.bool)
    (d0, v0), (d1, v1) = m0(x, mask), m1(x, mask)
    assert torch.allclose(v0, v1, atol=1e-5)
    a = d0.mode()
    assert torch.allclose(d0.log_prob_heads(a), d1.log_prob_heads(a), atol=1e-5)
    ActorCritic([64, 32], compact=True).load_state_dict(m1.state_dict())
    ActorCritic([64, 32], compact=True, align=64).load_state_dict(m0.state_dict())


@pytest.mark.parametrize("src_align,dst_align", [(0, 64), (64, 0)])
def test_resume_across_alignment_keeps_adam_state_usable(src_align, dst_align):
    """接續訓練時改了 --align-dims：模型與 Adam 狀態都要調成新寬度，之後的 optimizer step 不能出錯"""
    from joker_env.fast_ppo import ActorCritic, match_optimizer_state

    torch.manual_seed(0)
    src = ActorCritic([32, 16], compact=True, align=src_align)
    opt = torch.optim.Adam(src.parameters(), lr=1e-3)
    x = torch.randint(0, 3, (8, src.obs_dim)).float()
    mask = torch.ones(8, ACTION_MASK_SIZE, dtype=torch.bool)
    _, v = src(x, mask)
    v.sum().backward()
    opt.step()
    ck = {"model": src.state_dict(), "optim": opt.state_dict()}
    dst = ActorCritic([32, 16], compact=True, align=dst_align)
    dst.load_state_dict(ck["model"])
    opt2 = torch.optim.Adam(dst.parameters(), lr=1e-3)
    opt2.load_state_dict(match_optimizer_state(opt2, ck["optim"]))
    _, v2 = dst(x, mask)
    v2.sum().backward()
    opt2.step()
    real = min(src.vf_net[0].in_features, dst.vf_net[0].in_features)
    w = opt2.state[dst.vf_net[0].weight]["exp_avg"]
    assert w.shape == dst.vf_net[0].weight.shape
    if dst_align:  # 補出來的欄：權重與 Adam 狀態都保持 0
        assert not dst.vf_net[0].weight[:, real:].any() and not w[:, real:].any()


def test_align_hook_does_not_pad_other_observation_widths():
    """對齊的載入 hook 只補「對齊用的 0 欄」：觀測寬度不同（別的引擎版本）的 checkpoint 必須照常報錯，不能被靜默補 0"""
    from joker_env.fast_ppo import ActorCritic

    m = ActorCritic([32, 16], compact=True)
    sd = m.state_dict()
    for net in ("pi_net", "vf_net"):
        sd[f"{net}.0.weight"] = sd[f"{net}.0.weight"][:, :-24]  # 例如舊引擎少 24 維
    with pytest.raises(RuntimeError, match="size mismatch"):
        ActorCritic([32, 16], compact=True).load_state_dict(sd)
    with pytest.raises(RuntimeError, match="size mismatch"):
        ActorCritic([32, 16], compact=True, align=64).load_state_dict(sd)
    # 比較寬、多出來的欄不是 0（例如新引擎多了觀測欄位）：也不能載入
    sd = m.state_dict()
    for net in ("pi_net", "vf_net"):
        w = sd[f"{net}.0.weight"]
        sd[f"{net}.0.weight"] = torch.cat([w, torch.ones(w.shape[0], 24)], 1)
    with pytest.raises(RuntimeError, match="size mismatch"):
        ActorCritic([32, 16], compact=True).load_state_dict(sd)


def test_align_hook_converts_between_alignment_widths():
    """兩種對齊寬度（例如 8 與 64）之間可以互相載入，網路函數不變"""
    from joker_env.fast_ppo import ActorCritic

    torch.manual_seed(5)
    m8 = ActorCritic([32, 16], compact=True, align=8)
    m64 = ActorCritic([32, 16], compact=True, align=64)
    m64.load_state_dict(m8.state_dict())
    back = ActorCritic([32, 16], compact=True, align=8)
    back.load_state_dict(m64.state_dict())
    x = torch.randint(0, 3, (8, m8.obs_dim)).float()
    mask = torch.ones(8, ACTION_MASK_SIZE, dtype=torch.bool)
    assert torch.allclose(m8(x, mask)[1], m64(x, mask)[1], atol=1e-5)
    assert torch.equal(back.pi_net[0].weight, m8.pi_net[0].weight)
