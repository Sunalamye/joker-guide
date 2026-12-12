"""scripts/diagnose_*.py 的小工具"""
import collections
import importlib.util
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
