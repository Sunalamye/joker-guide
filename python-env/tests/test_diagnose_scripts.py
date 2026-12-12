"""scripts/diagnose_*.py 的小工具"""
import collections
import importlib.util

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hazard_is_deaths_over_games_that_reached_the_blind():
    dl = _load("diagnose_losses")
    w = collections.Counter({(2, "boss"): 5, (1, "big"): 25, (1, "small"): 50})
    h = dl.hazard(w, wins=20)
    # 照關卡順序（不是字母順序）；有人到達但沒人死的關也列出
    assert list(h)[:6] == ["ante 1 small", "ante 1 big", "ante 1 boss", "ante 2 small", "ante 2 big", "ante 2 boss"]
    assert h["ante 1 small"] == {"reached": 100, "died": 50, "hazard": 0.5}
    assert h["ante 1 big"] == {"reached": 50, "died": 25, "hazard": 0.5}
    assert h["ante 1 boss"] == {"reached": 25, "died": 0, "hazard": 0.0}
    assert h["ante 2 boss"] == {"reached": 25, "died": 5, "hazard": 0.2}
    # 有 20 局贏：一路列到 ante 8 boss，每關都是那 20 局
    assert h["ante 8 boss"] == {"reached": 20, "died": 0, "hazard": 0.0}
    # 沒有贏局：列到最後一個有人死的關為止
    h0 = dl.hazard(collections.Counter({(1, "small"): 3, (2, "big"): 1}), wins=0)
    assert list(h0)[-1] == "ante 2 big" and h0["ante 2 small"] == {"reached": 1, "died": 0, "hazard": 0.0}


def test_diagnose_scripts_name_every_action_type():
    from joker_env.obs_schema import ACTION_TYPE_COUNT

    for name in ("diagnose_losses", "diagnose_policy"):
        assert len(_load(name).ACTION_NAMES) == ACTION_TYPE_COUNT


def test_diagnose_losses_reports_boss_hazard(tmp_path):
    """整支腳本用一個未訓練的小模型跑 20 局：每個 Boss 的陣亡數不超過遇到數，Boss 名稱照 Rust 的順序"""
    pytest.importorskip("joker_core")
    import json
    import subprocess
    import sys

    import torch

    from joker_env.fast_ppo import ActorCritic

    torch.manual_seed(0)
    m = ActorCritic([16], compact=True)
    ck = tmp_path / "ck.pt"
    from joker_env.fast_ppo import engine_version, layout_fingerprint

    torch.save({"model": m.state_dict(), "args": {"net_arch": [16], "compact_obs": True},
                "engine_version": engine_version(), "layout": layout_fingerprint()}, ck)
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, str(root / "scripts/diagnose_losses.py"), "--fast", str(ck), "--episodes", "20",
                        "--n-envs", "10"], capture_output=True, text=True, cwd=root,
                       env={**__import__("os").environ, "PYTHONPATH": str(root / "python-env/src")}, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout)
    assert out["games"] == 20
    for name, h in out["boss_hazard"].items():
        assert 0 <= h["died"] <= h["reached"], name
    diagnose_losses = _load("diagnose_losses")
    assert diagnose_losses.BOSS_NAMES[0] == "The Hook" and diagnose_losses.BOSS_NAMES[27] == "The Tooth"
    assert len(diagnose_losses.BOSS_NAMES) == 28
