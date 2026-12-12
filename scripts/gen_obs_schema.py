#!/usr/bin/env python3
"""從 Rust 的觀測版面、動作常數與引擎版本產生 python-env/src/joker_env/obs_schema.py。

Rust 是唯一來源（rust-engine/src/game/obs_schema.rs、game/constants.rs）；Python 端的 gRPC 環境不一定裝了
joker_core，所以把同一張表寫成一個純 Python 檔。`--check` 只比對、不寫檔（CI 用）。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_RS = ROOT / "rust-engine/src/game/obs_schema.rs"
CONSTANTS_RS = ROOT / "rust-engine/src/game/constants.rs"
LIB_RS = ROOT / "rust-engine/src/lib.rs"
OUT = ROOT / "python-env/src/joker_env/obs_schema.py"

CONSTS = [
    "SCALAR_COUNT",
    "HAND_SIZE",
    "BASE_HAND_SIZE",
    "JOKER_SLOTS",
    "BASE_JOKER_SLOTS",
    "CONSUMABLE_SLOT_COUNT",
    "SHOP_JOKER_COUNT",
    "SHOP_VOUCHER_COUNT",
    "SHOP_PACK_COUNT",
    "PACK_SLOTS",
]


def parse_schema() -> list[tuple[str, str, int, str]]:
    text = SCHEMA_RS.read_text(encoding="utf-8")
    rows = re.findall(
        r'Field \{ name: "([^"]+)", kind: Kind::(Dense|Id), width: (\d+), vocab: "([^"]*)" \}', text
    )
    if not rows:
        sys.exit("no fields found in obs_schema.rs")
    return [(n, k.lower(), int(w), v) for n, k, w, v in rows]


def parse_constants() -> tuple[dict[str, int], list[tuple[str, int]]]:
    text = CONSTANTS_RS.read_text(encoding="utf-8")
    vals: dict[str, int] = {}
    for name in CONSTS:
        m = re.search(rf"pub const {name}: \w+ = (\d+);", text)
        if not m:
            sys.exit(f"constant {name} not found in constants.rs")
        vals[name] = int(m.group(1))
    types = [(n, int(v)) for n, v in re.findall(r"pub const ACTION_TYPE_(\w+): i32 = (\d+);", text) if n != "COUNT"]
    m = re.search(r"pub const ACTION_TYPE_COUNT: i32 = (\d+);", text)
    vals["ACTION_TYPE_COUNT"] = int(m.group(1))
    types.sort(key=lambda t: t[1])
    assert [v for _, v in types] == list(range(vals["ACTION_TYPE_COUNT"])), types
    return vals, types


def render() -> str:
    schema = parse_schema()
    consts, types = parse_constants()
    full = sum(w for _, _, w, _ in schema)
    raw = sum(w if k == "dense" else 1 for _, k, w, _ in schema)
    lines = [
        '"""觀測版面與動作常數（由 scripts/gen_obs_schema.py 從 Rust 產生，請勿手改）。',
        "",
        "SCHEMA：(名稱, 種類, 寬度, 詞彙)。dense 照抄數值；id 在完整觀測是寬度為 width 的 one-hot，",
        "在緊湊觀測是一個數 id+1（0 = 沒有）。",
        '"""',
        "",
        "SCHEMA = [",
    ]
    lines += [f"    ({n!r}, {k!r}, {w}, {v!r})," for n, k, w, v in schema]
    lines += [
        "]",
        "",
        f"FULL_SIZE = {full}",
        f"COMPACT_RAW = {raw}",
        f"COMPACT_SIZE = {(raw + 7) // 8 * 8}",
        "",
    ]
    lines += [f"{k} = {v}" for k, v in consts.items()]
    m = re.search(r'pub const ENGINE_VERSION: &str = "([^"]+)";', LIB_RS.read_text(encoding="utf-8"))
    if not m:
        sys.exit("ENGINE_VERSION not found in lib.rs")
    lines += ["", "# 這份版面所屬的引擎版本（gRPC 後端沒有 joker_core 時也能知道）", f"ENGINE_VERSION = {m.group(1)!r}"]
    lines += [""]
    lines += [f"ACTION_TYPE_{n} = {v}" for n, v in types]
    lines += ["", "ACTION_TYPE_NAMES = ["]
    lines += [f"    {n!r}," for n, _ in types]
    lines += ["]", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只比對，不一致時失敗")
    a = ap.parse_args()
    text = render()
    if a.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            sys.exit(f"{OUT.relative_to(ROOT)} is out of date: run scripts/gen_obs_schema.py")
        print("obs_schema.py up to date")
        return
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
