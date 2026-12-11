"""Evaluate a MaskablePPO checkpoint against a running Rust engine.

Usage:
    PYTHONPATH=python-env/src python scripts/evaluate.py MODEL.zip --port 50051 --episodes 200

Prints win rate, mean/median final ante, ante histogram and mean episode length.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from joker_env.batch_vec_env import JokerBatchVecEnv


def evaluate(model_path: Path, port: int, episodes: int, n_envs: int, deterministic: bool, seed: int) -> dict:
    env = JokerBatchVecEnv(address=f"127.0.0.1:{port}", n_envs=n_envs, track_metrics=False, seed=seed)
    model = MaskablePPO.load(str(model_path), device="cpu")
    obs = env.reset()
    antes, lengths, wins, truncs = [], [], 0, 0
    while len(antes) < episodes:
        actions, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=deterministic)
        obs, _, dones, infos = env.step(actions)
        for done, info in zip(dones, infos):
            if not done:
                continue
            antes.append(int(info.get("ante", 0)))
            lengths.append(int(info.get("episode_step", 0)))
            wins += int(info.get("game_end", 0) == 1)
            truncs += int(bool(info.get("step_limit_truncated", False)))
    antes, lengths = antes[:episodes], lengths[:episodes]
    result = {
        "model": str(model_path),
        "episodes": len(antes),
        "win_rate": wins / max(1, len(antes)),
        "mean_ante": float(np.mean(antes)),
        "median_ante": float(np.median(antes)),
        "ante_hist": dict(sorted(collections.Counter(antes).items())),
        "mean_len": float(np.mean(lengths)),
        "step_limit_truncations": truncs,
    }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.model, a.port, a.episodes, a.n_envs, not a.stochastic, a.seed), indent=2))
