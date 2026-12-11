"""Gymnasium environment backed by the in-process Rust engine (joker_core), no gRPC server needed.

    import gymnasium as gym
    import joker_env  # registers the environment

    env = gym.make("JokerGuide/Balatro-v0", deck="red", stake="white")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample(mask=...))

Observation: the full 1,654-dim vector (same layout as the gRPC environment).
Action: MultiDiscrete(ACTION_PARAM_SIZES), the same 17 heads as JokerGymEnv.
Action mask: `info["action_mask"]` and `env.action_masks()` (46 bools, the per-head masks
concatenated; works with sb3-contrib's MaskablePPO). Reward: the Rust port of reward.py
(bit-identical), optionally with a reward config from configs/reward/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from joker_env.env import ACTION_MASK_SIZE, ACTION_PARAM_SIZES, TOTAL_OBS_SIZE, _parse_action


class BalatroEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, deck: str = "red", stake: str = "white", reward_config: Optional[str] = None):
        """deck / stake: names such as "red", "blue" / "white" ... "gold".
        reward_config: path to a JSON file in configs/reward/ or the JSON text itself (None = default)."""
        try:
            import joker_core
        except ImportError as e:  # pragma: no cover - depends on the install
            raise ImportError(
                "BalatroEnv needs the joker_core extension: "
                "cd rust-engine/py && maturin build --release -o dist && pip install dist/joker_core-*.whl"
            ) from e
        text = None
        if reward_config is not None:
            if reward_config.lstrip().startswith("{"):
                text = reward_config
            else:
                text = Path(reward_config).read_text(encoding="utf-8")  # FileNotFoundError if missing
        self._core = joker_core.BatchEnv(1, compact=False, reward_config=text, deck=deck, stake=stake)
        assert self._core.obs_width == TOTAL_OBS_SIZE
        self.deck, self.stake = deck, stake
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(TOTAL_OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(ACTION_PARAM_SIZES)
        self._mask = np.zeros(ACTION_MASK_SIZE, dtype=bool)
        self._return = 0.0
        self._needs_reset = True

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        game_seed = int(self.np_random.integers(1, 2**63 - 1))
        obs, mask, _, _ = self._core.reset(seeds=[game_seed])
        self._mask = mask[0].copy()
        self._return = 0.0
        self._needs_reset = False
        return obs[0].copy(), {"action_mask": self._mask.copy(), "game_seed": game_seed}

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("call reset() before step() (the previous episode ended)")
        a_type, a_id = _parse_action(action)
        obs, mask, rew, term, trunc, terminal_obs, finished = self._core.step_fast(
            np.array([a_type], dtype=np.int64), np.array([a_id], dtype=np.int64)
        )
        reward = float(rew[0])
        self._return += reward
        terminated, truncated = bool(term[0]), bool(trunc[0])
        info: Dict[str, Any] = {}
        if terminated or truncated:
            # the engine has already started a new game; return the final observation of this one
            ep_return, length, ante, win = finished[0]
            info.update(episode_return=float(ep_return), episode_length=int(length), ante=int(ante), win=bool(win))
            obs_out = terminal_obs[0].copy()
            self._mask = np.zeros(ACTION_MASK_SIZE, dtype=bool)
            self._needs_reset = True
        else:
            obs_out = obs[0].copy()
            self._mask = mask[0].copy()
        info["action_mask"] = self._mask.copy()
        return obs_out, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """per-head masks concatenated (46 bools); the interface sb3-contrib's MaskablePPO expects"""
        return self._mask.copy()
