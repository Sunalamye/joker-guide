#!/usr/bin/env python3
"""Figures for docs/RESEARCH_LOG.md from results/ (training curves, JG-Eval points, hazard rates).

Usage: python scripts/plot_curves.py            # writes docs/figures/*.png
Needs pandas and matplotlib.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "figures"

# Categorical slots, fixed order (validated: adjacent CVD ΔE ≥ 11.8, light surface).
C = {"base": "#257de0", "sharedrel": "#f47230", "shared": "#f47230", "relheads": "#00b894", "bs4096": "#f2a600"}
NAME = {
    "base": "base",
    "sharedrel": "shared trunk + relevant heads",
    "shared": "shared trunk",
    "relheads": "relevant heads",
    "bs4096": "batch 4096",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 150,
    }
)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Label positions at least `gap` apart, as close to ys as possible (keeps order)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    shift = (sum(ys) - sum(pos)) / len(pos)
    pos = [p + shift for p in pos]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def fig_round2(curves: pd.DataFrame) -> None:
    """Mean ante over training time: per-seed training curves (thin) and JG-Eval points (markers)."""
    pts = pd.DataFrame(json.loads((RES / "2026-12-12_ablation_100M.json").read_text())["points"])
    tr = curves[(curves.experiment == "ablation_100M") & (curves.metric == "game/final_ante_mean")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, xkey, xlabel in [
        (axes[0], "steps", "environment steps (millions)"),
        (axes[1], "minutes", "training time on one T4 (minutes, compile excluded)"),
    ]:
        for cfg in ["base", "sharedrel"]:
            for _, g in tr[tr.config == cfg].groupby("seed"):
                x = g.step / 1e6 if xkey == "steps" else g.wall_seconds / 60
                ax.plot(x, g.value.rolling(3, min_periods=1).mean(), color=C[cfg], lw=1, alpha=0.35)
            p = pts[pts.cfg == cfg].copy()
            p["minutes"] = p.train_seconds / 60
            p["steps_m"] = p.steps / 1e6
            m = p.groupby("steps_m", as_index=False).agg(mean_ante=("mean_ante", "mean"), minutes=("minutes", "mean"))
            x = m.steps_m if xkey == "steps" else m.minutes
            ax.plot(x, m.mean_ante, "-", color=C[cfg], lw=2, marker="o", ms=5, mec="white", mew=1.5, zorder=3)
            if xkey == "minutes":
                ax.annotate(f"{NAME[cfg]}  {m.mean_ante.iloc[-1]:.2f}", (x.iloc[-1], m.mean_ante.iloc[-1]),
                            xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("mean ante reached")
    axes[1].set_xlim(0, 21)
    fig.suptitle(
        "Engine 0.3.1, 100M steps, 3 seeds: the faster network learns less",
        x=0.01, ha="left", color=TEXT, fontsize=11,
    )
    fig.text(
        0.01, -0.02,
        "Lines with markers: JG-Eval v1 (1,000 games) every 25M steps, mean over seeds (base: seeds 1-2 before 100M, 0-2 at 100M).\n"
        "Thin lines: per-seed mean ante of games finished during training (base: seeds 1-2; seed 0 has no saved log). Data: results/2026-12-12_ablation_100M.json, results/curves/.",
        color=TEXT2, fontsize=8, va="top",
    )
    fig.tight_layout()
    fig.savefig(OUT / "ablation_100M_mean_ante.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_round1(curves: pd.DataFrame) -> None:
    tr = curves[(curves.experiment == "ablation_50M") & (curves.metric == "game/final_ante_mean")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    cfgs = ["base", "shared", "relheads", "bs4096"]
    ends = []
    for cfg in cfgs:
        g = tr[tr.config == cfg].groupby("step", as_index=False).value.mean()
        y = g.value.rolling(3, min_periods=1).mean()
        ax.plot(g.step / 1e6, y, color=C[cfg], lw=2)
        ends.append((g.step.iloc[-1] / 1e6, y.iloc[-1]))
    final = pd.DataFrame(json.loads((RES / "2026-12-12_ablation_50M.json").read_text())["aggregate"]).T["mean_ante_avg"]
    label_y = _spread([e[1] for e in ends], gap=0.018)
    for cfg, (x, y), ly in zip(cfgs, ends, label_y):
        ax.plot([x], [y], "o", ms=5, color=C[cfg], mec="white", mew=1.5, zorder=4)
        ax.annotate(f"{NAME[cfg]}  (eval {final[cfg]:.2f})", (x, y), xytext=(x + 1.5, ly), textcoords="data",
                    va="center", fontsize=9, color=TEXT, annotation_clip=False)
    ax.set_xlim(0, 75)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("mean ante reached")
    ax.set_title("Engine 0.3.1, 50M steps: no configuration clearly ahead", loc="left", color=TEXT, fontsize=11)
    fig.text(
        0.01, -0.02,
        "Mean over 3 seeds of the mean ante of games finished during training (3-point rolling mean); "
        "in brackets, the JG-Eval v1 mean over seeds at 50M.\n"
        "The relevant-heads rise comes from seed 0 alone (eval 1.58; seeds 1-2: 1.20, 1.17). "
        "Data: results/curves/2026-12-12_ablation_curves.csv, results/2026-12-12_ablation_50M.json.",
        color=TEXT2, fontsize=8, va="top",
    )
    fig.tight_layout()
    fig.savefig(OUT / "ablation_50M_mean_ante.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_hazard() -> None:
    d = json.loads((RES / "2026-12-12_v031_hazard_by_blind.json").read_text())["hazard_by_ante_blind"]
    df = pd.DataFrame([dict(key=k, **v) for k, v in d.items()])  # keys like "ante 1 small"
    df = df[df["reached"] >= 30]  # too few games past ante 5 for a rate
    label = df["key"].str.replace("ante ", "", regex=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(len(df)), df["hazard"] * 100, color="#257de0", width=0.7)
    for b, h, n in zip(bars, df["hazard"], df["reached"]):
        ax.annotate(f"{h:.0%}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(df)), label, rotation=0, fontsize=8)
    ax.set_xlabel("ante and blind")
    ax.set_ylabel("games lost here / games that reached it (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Where the 100M-step agent loses: a third of games end at the first blind",
                 loc="left", color=TEXT, fontsize=11)
    fig.text(0.01, -0.02,
             "Engine 0.3.1, seed 0, 100M steps, 1,000 games (JG-Eval v1 seeds); blinds reached by fewer than 30 games omitted. "
             "Data: results/2026-12-12_v031_hazard_by_blind.json.",
             color=TEXT2, fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "hazard_by_blind.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(RES / "curves" / "2026-12-12_ablation_curves.csv")
    fig_round2(curves)
    fig_round1(curves)
    fig_hazard()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
