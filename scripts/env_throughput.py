"""PyO3 BatchEnv.step_fast_into 純環境吞吐（不含 GPU）：  RAYON_NUM_THREADS=k python scripts/env_throughput.py"""
import os
import sys
import time

import numpy as np
import joker_core as jc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
env = jc.BatchEnv(N, seed=1, compact=True)
w = env.obs_width

obs = np.zeros((N, w), np.float32)
mask = np.zeros((N, jc.ACTION_MASK_SIZE), bool)
rew, term, trunc = np.zeros(N, np.float32), np.zeros(N, bool), np.zeros(N, bool)
o, m, _, _ = env.reset([i + 1 for i in range(N)])
mask[:] = m
rng = np.random.default_rng(0)
aid = np.zeros(N, np.int64)
times = []
for it in range(400):
    legal = mask[:, : jc.ACTION_TYPE_COUNT] * rng.random((N, jc.ACTION_TYPE_COUNT))
    at = legal.argmax(1).astype(np.int64)
    aid[:] = np.where(at == 0, rng.integers(1, 256, N), rng.integers(0, 2, N))
    t = time.perf_counter()
    env.step_fast_into(at, aid, obs, mask, rew, term, trunc)
    times.append(time.perf_counter() - t)
ts = np.array(times[50:])
print(f"N={N} threads={os.environ.get('RAYON_NUM_THREADS', 'default')}: {ts.mean() * 1e3:.3f} ms/step "
      f"(median {np.median(ts) * 1e3:.3f}) = {N / ts.mean():,.0f} env-steps/s, {ts.mean() / N * 1e6:.2f} µs/env-step")
