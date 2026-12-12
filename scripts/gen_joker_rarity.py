"""data/joker-meta.json → rust-engine/src/game/joker_rarity.rs（官方 Joker 資料：稀有度、價格、貼紙 / Blueprint 相容性）

    python scripts/gen_joker_rarity.py          # 重新生成
    python scripts/gen_joker_rarity.py --check  # CI：生成結果必須與檔案相同
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity_audit as fa  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rust-engine" / "src" / "game" / "joker_rarity.rs"
RARITY = {"common": 1, "uncommon": 2, "rare": 3, "legendary": 4}


def render() -> str:
    data = json.loads((ROOT / "data" / "joker-meta.json").read_text(encoding="utf-8"))
    official = {fa.norm(name): v for name, v in data["jokers"].items()}
    by_id = {}
    for engine_id in fa.joker_table():
        canon = fa.canonical("jokers", engine_id)
        if canon in official:
            if canon in {fa.canonical("jokers", e) for e in by_id}:
                raise SystemExit(f"two engine ids map to the same official joker: {canon}")
            by_id[engine_id] = official[canon]
    missing = sorted(set(official) - {fa.canonical("jokers", e) for e in by_id})
    if missing:
        raise SystemExit(f"official jokers without an engine id: {missing}")

    def table(fn: str, ty: str, field: str, fmt) -> str:
        arms = "\n".join(f"        JokerId::{e} => Some({fmt(v[field])})," for e, v in by_id.items())
        return f"#[allow(unreachable_patterns)]\npub fn {fn}(id: JokerId) -> Option<{ty}> {{\n    match id {{\n{arms}\n        _ => None,\n    }}\n}}\n"

    b = lambda x: "true" if x else "false"
    return (
        "//! 官方 Joker 資料（遊戲 " + data["version"] + "）：稀有度 1–4、基礎價格、能否 Eternal / Perishable、Blueprint 相容。\n"
        "//! 由 scripts/gen_joker_rarity.py 從 data/joker-meta.json 生成，請勿手改。\n"
        "//! None = 遊戲裡不存在的 id（自創牌或保留位），永遠不會出現在商店或卡包。\n"
        "use super::JokerId;\n\n"
        + table("official_rarity", "u8", "rarity", str) + "\n"
        + table("official_cost", "i64", "cost", str) + "\n"
        + table("eternal_compat", "bool", "eternal_compat", b) + "\n"
        + table("perishable_compat", "bool", "perishable_compat", b) + "\n"
        + table("blueprint_compat", "bool", "blueprint_compat", b) + "\n"
        + table("game_key", "&'static str", "key", lambda k: '"' + k + '"') + "\n"
        + "/// 遊戲內部代號（例如 \"j_joker\"）→ JokerId\n"
        + "pub fn from_game_key(key: &str) -> Option<JokerId> {\n    match key {\n"
        + "\n".join(f'        "{v["key"]}" => Some(JokerId::{e}),' for e, v in by_id.items())
        + "\n        _ => None,\n    }\n}\n"
    )


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            raise SystemExit("joker_rarity.rs is out of date: run python scripts/gen_joker_rarity.py")
        print("joker_rarity.rs up to date")
    else:
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT}")
