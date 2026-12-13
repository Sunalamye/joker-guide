#!/usr/bin/env python3
"""Figures for the 2026-12 method screening (engine 0.5) and the engine 0.6 runs: mean ante at 100M steps per method,
one dot per seed, against the reference runs. Reads results/*.json; writes docs/figures/*.png.

    python scripts/plot_screening.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
BLUE, GRAY_BAND = "#257de0", "#e6e6e6"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STEP = 100007936

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def finals(path: Path, rename=None) -> dict[str, list[float]]:
    d = json.loads(path.read_text())
    out = defaultdict(list)
    for p in d["points"]:
        if p["steps"] == STEP:
            name = (rename or {}).get(p["cfg"], p["cfg"])
            out[name].append(p["mean_ante"])
    return out


def strip(rows: dict[str, list[float]], ref: tuple[float, float], ref_label: str, title: str, note: str, out: Path):
    order = sorted(rows, key=lambda k: sum(rows[k]) / len(rows[k]))
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(order) + 1.4))
    if ref[0] == ref[1]:
        ax.axvline(ref[0], color="#b0b0b0", ls="--", lw=1.2, zorder=1)
    else:
        ax.axvspan(ref[0], ref[1], color=GRAY_BAND, zorder=0, lw=0)
    ax.text(ref[1] + 0.04, len(order) - 0.35, ref_label, color=TEXT2, fontsize=8, va="top")
    for y, k in enumerate(order):
        xs = rows[k]
        ax.plot(xs, [y] * len(xs), "o", ms=8, color=BLUE, mec="white", mew=2, zorder=3)
        if len(xs) > 1:
            ax.plot([min(xs), max(xs)], [y, y], color=BLUE, lw=2, zorder=2)
        ax.annotate(f"{sum(xs) / len(xs):.2f}" + (f" ({len(xs)} seeds)" if len(xs) > 1 else ""),
                    (max(xs), y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(order)), order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean ante at 100M steps (JG-Eval v1, 1,000 games)")
    lo = min(min(v) for v in rows.values())
    hi = max(max(v) for v in rows.values())
    ax.set_xlim(lo - 0.1, hi + 0.45)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    fig.text(0.01, -0.01, note, color=TEXT2, fontsize=8, va="top", wrap=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


def main():
    s = finals(ROOT / "results" / "2026-12-12_methods_screening_v050.json")
    # reference band: the base of this round and the three 0.5 seeds of v050_boss_100M
    ref = finals(ROOT / "results" / "2026-12-12_v050_boss_100M.json")
    base = s.pop("base") + sum(ref.values(), [])
    strip(s, (min(base), max(base)), f"base\n{min(base):.2f}–{max(base):.2f}\n({len(base)} runs)",
          "Engine 0.5.0: one method at a time, 100M steps",
          "Dots are seeds; the gray band spans the base runs (512-512-256 tanh, 2048 envs). "
          "stratify ran with a grouping bug (see the results file).",
          OUT / "screening_v050_mean_ante.png")
    p6 = ROOT / "results" / "2026-12-13_v060_100M.json"
    if not p6.exists():
        p6 = ROOT / "results" / "2026-12-12_v060_100M.json"
    if p6.exists():
        r6 = finals(p6)
        b6 = r6.pop("v060_base")
        strip({k.replace("v060_", ""): v for k, v in r6.items()}, (min(b6), max(b6)),
              f"base {sum(b6) / len(b6):.2f}", "Engine 0.6.0, 100M steps (256-256-256 tanh unless named)",
              "Dots are seeds (2 seeds for minimal_arch30; 1 seed otherwise); vertical line is v060_base (4.57, default reward, 256-256-256 tanh).\n"
              "L4 and T4 ran slightly different PR #48 commits (see results/2026-12-13_v060_100M.json).",
              OUT / "v060_100M_mean_ante.png")


if __name__ == "__main__":
    main()
