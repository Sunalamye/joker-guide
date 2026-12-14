#!/usr/bin/env python3
"""Reproduce the bounded native-only 2/8 Rayon-worker parity probe.

This is the probe code previously executed during the CPU allocation review,
saved afterward for reproducibility. It performs no policy training and reads
no checkpoint or holdout. Each worker configuration runs two modes, each with
32 environments and 200 fixed-rule steps. Run with the intended joker_core and
NumPy installed in the selected Python interpreter.
"""

import concurrent.futures
import json
import os
import subprocess
import sys
import time


CODE = r'''
import hashlib,json,numpy as np,joker_core
results={}
for mode in ('fresh','failure-replay'):
    env=joker_core.BatchEnv(32,seed=4052242822,compact=True,deck='red',stake='white',smart_tarot=True,auto_forced=False)
    if mode=='failure-replay':
        env.set_start_mode(mode,seed=4052242823,failure_seeds=[101,202,303,404],failure_replay_p=.25)
    obs,mask,_,_=env.reset()
    rew=np.empty(32,dtype=np.float32); term=np.empty(32,dtype=bool); trunc=np.empty(32,dtype=bool)
    h=hashlib.sha256(); ended=0; max_done=0
    for _ in range(200):
        at=np.empty(32,dtype=np.int64); aid=np.zeros(32,dtype=np.int64)
        for i in range(32):
            at[i]=next(t for t in (17,3,4,6,14,18) if mask[i,t])
            if at[i]==3: aid[i]=np.flatnonzero(mask[i,43:46])[0]
        terminal,finished=env.step_fast_into(at,aid,obs,mask,rew,term,trunc)
        nd=int(np.count_nonzero(term|trunc)); ended+=nd; max_done=max(max_done,nd)
        for x in (at,aid,obs,mask,rew,term,trunc,terminal,finished):
            h.update(np.asarray(x).tobytes())
    results[mode]={'trajectory_sha256':h.hexdigest(),'transitions':6400,'finished_episodes':ended,'max_same_step_done_slots':max_done,'start_stats':list(env.start_stats)}
print(json.dumps(results,sort_keys=True))
'''


def run(n):
    env = os.environ.copy()
    env.update(RAYON_NUM_THREADS=str(n), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', CODE], capture_output=True,
                            text=True, env=env, timeout=50)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return n, json.loads(result.stdout)


def main():
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        out = dict(pool.map(run, (2, 8)))
    assert out[2] == out[8], out
    assert out[2]['failure-replay']['start_stats'][1] > 0
    assert out[2]['failure-replay']['max_same_step_done_slots'] > 1
    print(json.dumps({
        'rayon_workers': [2, 8],
        'identical_all_outputs': True,
        'modes': out[2],
        'elapsed_seconds': round(time.monotonic() - started, 3),
        'scope': 'fixed deterministic native action rule; no policy training or holdout',
    }, indent=2))


if __name__ == '__main__':
    main()
