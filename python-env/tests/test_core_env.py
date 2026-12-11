"""gymnasium.make("JokerGuide/Balatro-v0")：同行程引擎的 Gymnasium 環境"""

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("joker_core")

import joker_env  # noqa: E402,F401  (registers the environment)
from joker_env.env import ACTION_MASK_SIZE, ACTION_PARAM_SIZES, TOTAL_OBS_SIZE  # noqa: E402


def _masked_sample(env, info, rng):
    """sample one value per head from that head's slice of the 46-bool mask"""
    mask = info["action_mask"]
    out, off = [], 0
    for size in ACTION_PARAM_SIZES:
        legal = np.flatnonzero(mask[off : off + size])
        out.append(int(rng.choice(legal)) if len(legal) else 0)
        off += size
    return np.array(out)


def test_env_checker_passes():
    from gymnasium.utils.env_checker import check_env

    env = gym.make("JokerGuide/Balatro-v0").unwrapped
    check_env(env, skip_render_check=True)


def test_spaces_and_reset_determinism():
    env = gym.make("JokerGuide/Balatro-v0", deck="red", stake="white")
    assert env.observation_space.shape == (TOTAL_OBS_SIZE,)
    assert list(env.action_space.nvec) == ACTION_PARAM_SIZES
    o1, i1 = env.reset(seed=123)
    o2, i2 = env.reset(seed=123)
    assert np.array_equal(o1, o2) and i1["game_seed"] == i2["game_seed"]
    assert i1["action_mask"].shape == (ACTION_MASK_SIZE,) and i1["action_mask"].any()


def test_masked_random_episode_finishes_and_reports():
    env = gym.make("JokerGuide/Balatro-v0")
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=1)
    total = 0.0
    for _ in range(5000):
        obs, r, term, trunc, info = env.step(_masked_sample(env, info, rng))
        total += r
        assert obs.shape == (TOTAL_OBS_SIZE,)
        if term or trunc:
            assert info["ante"] >= 1 and info["episode_length"] >= 1
            assert info["episode_return"] == pytest.approx(total, rel=1e-4, abs=1e-4)
            break
    else:
        pytest.fail("episode did not end")
    with pytest.raises(RuntimeError):
        env.step(env.action_space.sample())


def test_reward_config_path_and_text():
    from pathlib import Path

    cfg = Path(__file__).resolve().parents[2] / "configs" / "reward" / "minimal.json"
    gym.make("JokerGuide/Balatro-v0", reward_config=str(cfg)).reset(seed=0)
    gym.make("JokerGuide/Balatro-v0", reward_config=cfg.read_text()).reset(seed=0)
    with pytest.raises(ValueError):
        gym.make("JokerGuide/Balatro-v0", reward_config='{"no_such_key": 1}')
    with pytest.raises(FileNotFoundError):
        gym.make("JokerGuide/Balatro-v0", reward_config="no/such/file.json")


def test_maskable_ppo_smoke():
    sb3c = pytest.importorskip("sb3_contrib")
    env = gym.make("JokerGuide/Balatro-v0").unwrapped
    model = sb3c.MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1, verbose=0, seed=0)
    model.learn(total_timesteps=128)


def test_masked_samples_parse_to_actions_the_mask_allows():
    """每個頭從遮罩的那一段取樣，解析出的 (類型, 參數) 必須是遮罩允許的那一格（參數欄位錯了就會失敗）"""
    from joker_env.obs_layout import MASK_OFFSETS, PARAM_COLUMN, parse_action
    from joker_env.obs_schema import ACTION_TYPE_SELECT, HAND_SIZE

    seg_of_col = {}
    starts = np.cumsum([0] + ACTION_PARAM_SIZES)
    for name, off in MASK_OFFSETS.items():
        for col, s in enumerate(starts[:-1]):
            if s == off:
                seg_of_col[col] = off
    env = gym.make("JokerGuide/Balatro-v0")
    rng = np.random.default_rng(3)
    obs, info = env.reset(seed=4)
    checked = 0
    for _ in range(3000):
        act = _masked_sample(env, info, rng)
        at, aid = parse_action(act)
        mask = info["action_mask"]
        assert mask[at]
        if at in PARAM_COLUMN:
            col = PARAM_COLUMN[at]
            assert mask[seg_of_col[col] + aid], (at, aid)
            checked += 1
        elif at == ACTION_TYPE_SELECT:
            for i in range(HAND_SIZE):
                if (aid >> i) & 1:
                    assert mask[MASK_OFFSETS["select"] + 2 * i + 1]
        obs, r, term, trunc, info = env.step(act)
        if term or trunc:
            obs, info = env.reset(seed=int(rng.integers(1, 10**6)))
    assert checked > 100
