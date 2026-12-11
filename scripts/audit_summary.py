"""docs/AUDIT_FULL.md 的進度統計：數每一列的 verdict，寫進 / 檢查文件開頭的摘要區塊。

    python scripts/audit_summary.py --write   # 更新摘要
    python scripts/audit_summary.py --check   # CI：摘要必須與表格一致，且每列格式正確
"""
import collections
import re
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "AUDIT_FULL.md"
VERDICTS = ("OK", "WRONG", "MISSING", "INVENTED", "UNVERIFIED")
BEGIN, END = "<!-- audit-summary:begin -->", "<!-- audit-summary:end -->"
COLUMNS = 8  # area | item | engine | real | source | verdict | test | fix


def rows(text: str):
    out = []
    in_ledger = False  # 只讀表頭是 "| area |" 的表格（其他表格如版本表、摘要表略過）
    for line in text.splitlines():
        if not line.startswith("|"):
            in_ledger = False
            continue
        if line.startswith("| area | item"):
            in_ledger = True
            continue
        if not in_ledger or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != COLUMNS:
            raise SystemExit(f"row has {len(cells)} cells, expected {COLUMNS}: {line[:120]}")
        verdict = cells[5].split()[0] if cells[5] else ""
        if verdict not in VERDICTS:
            raise SystemExit(f"bad verdict {cells[5]!r}: {line[:120]}")
        if verdict in ("OK",) and not cells[6]:
            raise SystemExit(f"OK row without a test: {line[:120]}")
        out.append((cells[0], verdict, cells[7]))
    return out


def summary(text: str) -> str:
    rs = rows(text)
    by_verdict = collections.Counter(v for _, v, _ in rs)
    fixed = sum(1 for _, v, fix in rs if v in ("WRONG", "MISSING", "INVENTED") and fix)
    open_ = sum(1 for _, v, fix in rs if v in ("WRONG", "MISSING", "INVENTED") and not fix)
    by_area = collections.defaultdict(collections.Counter)
    for area, v, fix in rs:
        by_area[area][v] += 1
    lines = [
        BEGIN,
        f"**{len(rs)} items listed.** " + ", ".join(f"{v}: {by_verdict.get(v, 0)}" for v in VERDICTS)
        + f". Of the WRONG / MISSING / INVENTED items, **{fixed} fixed**, **{open_} still open**.",
        "",
        "| area | " + " | ".join(VERDICTS) + " |",
        "|---|" + "---|" * len(VERDICTS),
    ]
    for area in sorted(by_area):
        lines.append(f"| {area} | " + " | ".join(str(by_area[area].get(v, 0)) for v in VERDICTS) + " |")
    lines.append(END)
    return "\n".join(lines)


def main():
    text = DOC.read_text(encoding="utf-8")
    new = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), summary(text), text, flags=re.S)
    if "--check" in sys.argv:
        if new != text:
            raise SystemExit("docs/AUDIT_FULL.md summary is out of date: run python scripts/audit_summary.py --write")
        print("AUDIT_FULL.md summary up to date")
    else:
        DOC.write_text(new, encoding="utf-8")
        print(summary(text).splitlines()[1])


if __name__ == "__main__":
    main()
