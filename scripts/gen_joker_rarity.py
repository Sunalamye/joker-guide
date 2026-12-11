"""data/joker-rarity.json → rust-engine/src/game/joker_rarity.rs（官方稀有度表）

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
    data = json.loads((ROOT / "data" / "joker-rarity.json").read_text(encoding="utf-8"))
    official = {fa.norm(name): RARITY[r] for name, r in data["rarity"].items()}
    arms = []
    seen = set()
    for engine_id in fa.joker_table():
        canon = fa.canonical("jokers", engine_id)
        if canon in official:
            if canon in seen:
                raise SystemExit(f"two engine ids map to the same official joker: {canon}")
            seen.add(canon)
            arms.append(f"        JokerId::{engine_id} => Some({official[canon]}),")
    missing = sorted(set(official) - seen)
    if missing:
        raise SystemExit(f"official jokers without an engine id: {missing}")
    return (
        "//! 官方 Joker 稀有度（1 = Common, 2 = Uncommon, 3 = Rare, 4 = Legendary）。\n"
        "//! 由 scripts/gen_joker_rarity.py 從 data/joker-rarity.json 生成，請勿手改。\n"
        f"//! 來源：{data['source']}（{data['retrieved']}）\n"
        "//! None = 遊戲裡不存在的 id（自創牌或保留位），永遠不會出現在商店或卡包。\n"
        "use super::JokerId;\n\n"
        "pub fn official_rarity(id: JokerId) -> Option<u8> {\n"
        "    match id {\n" + "\n".join(arms) + "\n        _ => None,\n    }\n}\n"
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
