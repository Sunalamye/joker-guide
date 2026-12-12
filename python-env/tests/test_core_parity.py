"""PyO3（joker_core）與 gRPC 引擎的逐步對拍：同 seed、同動作序列 ⇒ obs / mask / info / done 完全一致

需要 joker_core 已安裝，且 rust-engine/target/release/joker_env 已編譯；否則略過。
"""
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

from joker_env.obs_schema import ACTION_TYPE_COUNT, HAND_SIZE  # noqa: E402
import pytest

joker_core = pytest.importorskip("joker_core")

from joker_env.client import JokerEnvClient  # noqa: E402
from joker_env.env import _info_to_dict  # noqa: E402
from joker_env.fast_ppo import CoreBatchEnv  # noqa: E402
from joker_env.proto import joker_guide_pb2  # noqa: E402

ENGINE = Path(__file__).resolve().parents[2] / "rust-engine" / "target" / "release" / "joker_env"


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def grpc_client():
    if not ENGINE.exists():
        pytest.skip("rust engine binary not built")
    port = _free_port()
    proc = subprocess.Popen([str(ENGINE), "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    try:
        yield JokerEnvClient(f"127.0.0.1:{port}")
    finally:
        proc.kill()


@pytest.mark.parametrize("seed", [1, 7, 42, 2026])
def test_pyo3_matches_grpc_step_by_step(grpc_client, seed):
    n = 8
    rng = np.random.default_rng(seed)
    seeds = [int(x) for x in rng.integers(1, 1 << 62, size=n)]
    core = CoreBatchEnv(n)
    obs_c, mask_c = core.reset(seeds)
    sids, obs_g, mask_g = [], [], []
    for s in seeds:
        r = grpc_client.reset_with_session(0, seed=s)
        sids.append(r.session_id)
        obs_g.append(np.asarray(r.observation.features.data, dtype=np.float32))
        mask_g.append(np.asarray(r.observation.action_mask.data) > 0.5)
    np.testing.assert_array_equal(obs_c, np.stack(obs_g))
    np.testing.assert_array_equal(mask_c, np.stack(mask_g))
    alive = np.ones(n, dtype=bool)
    for _step in range(400):
        if not alive.any():
            break
        at = np.zeros(n, dtype=np.int64)
        aid = np.zeros(n, dtype=np.int64)
        for i in range(n):
            legal = np.flatnonzero(mask_c[i, :ACTION_TYPE_COUNT])
            at[i] = rng.choice(legal) if len(legal) else 0
            aid[i] = int(rng.integers(1, 256)) if at[i] == 0 else int(rng.integers(0, 2))
        obs_c, mask_c, _, term, trunc, _, _ = core.step_raw(at, aid)
        done_c = term | trunc
        reqs = [joker_guide_pb2.StepRequest(action=joker_guide_pb2.Action(action_type=int(at[i]), action_id=int(aid[i]), params=[]),
                                            session_id=sids[i]) for i in range(n)]
        resps = grpc_client.step_batch(reqs).responses
        for i, r in enumerate(resps):
            if not alive[i]:
                continue
            info_g = _info_to_dict(r.info)
            info_c = core.last_infos[i]
            for k, v in info_g.items():
                assert info_c[k] == pytest.approx(v, abs=1e-5), (k, _step, i)
            assert bool(r.done) == bool(done_c[i])
            if r.done:
                alive[i] = False  # gRPC 不自動 reset；之後不再比對此環境
                continue
            np.testing.assert_array_equal(obs_c[i], np.asarray(r.observation.features.data, dtype=np.float32))
            np.testing.assert_array_equal(mask_c[i], np.asarray(r.observation.action_mask.data) > 0.5)
