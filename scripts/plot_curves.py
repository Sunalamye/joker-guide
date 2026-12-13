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


def fig_progress() -> None:
    """Mean ante and win rate by training steps across engine releases (JG-Eval v1 points)."""

    def points(name, cfg=None):
        pts = json.loads((RES / name).read_text())["points"]
        df = pd.DataFrame([p for p in pts if cfg is None or p["cfg"] == cfg])
        return df.groupby("steps", as_index=False).agg(mean_ante=("mean_ante", "mean"), win_rate=("win_rate", "mean"), n=("seed", "count"))

    series = [
        # ablation_100M already holds base seed 0 at 100M (the v031_red_white_s0 run), so no extra point
        ("engine 0.3.1, 1024 envs", "#257de0", points("2026-12-12_ablation_100M.json", "base")),
        ("engine 0.4.0 (hand features), 1024 envs", "#f47230", points("2026-12-12_v040_hand_100M.json")),
        ("engine 0.5.0 (boss rules), 2048 envs", "#00b894", points("2026-12-12_v050_boss_100M.json")),
        ("engine 0.4.0, 2048 envs, 1B steps", "#f2a600", points("2026-12-12_v040_big_1B.json")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, scale, ylabel in [
        (axes[0], "mean_ante", 1, "mean ante reached"),
        (axes[1], "win_rate", 100, "win rate (%)"),
    ]:
        for label, color, df in series:
            ax.plot(df.steps / 1e6, df[key] * scale, "-", color=color, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=label)
        ax.set_xscale("log")
        ax.set_xticks([25, 50, 100, 200, 500, 1000], ["25M", "50M", "100M", "200M", "500M", "1B"])
        ax.minorticks_off()
        ax.set_xlabel("environment steps (log scale)")
        ax.set_ylabel(ylabel)
    last = series[-1][2].iloc[-1]
    axes[0].annotate(f"{last.mean_ante:.2f}", (last.steps / 1e6, last.mean_ante), xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    axes[1].annotate(f"{last.win_rate:.1%}", (last.steps / 1e6, last.win_rate * 100), xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.suptitle("Joker Guide PPO on Balatro (Red Deck / White Stake): from 0.1% to 5.8% wins", x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.text(
        0.01, -0.02,
        "JG-Eval v1 (1,000 games) at each saved checkpoint; mean over seeds (3 per 100M configuration, 1 for the 1B run). "
        "Entropy and learning rate anneal over each run's length,\n"
        "so the early points of the 1B run are not 100M runs. Engines differ only in what the agent observes. "
        "Data: results/2026-12-12_{ablation_100M,v040_hand_100M,v050_boss_100M,v040_big_1B}.json.",
        color=TEXT2, fontsize=8, va="top",
    )
    fig.tight_layout()
    fig.savefig(OUT / "progress_mean_ante_win_rate.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


SHOWDOWN = {"Violet Vessel", "Crimson Heart", "Verdant Leaf", "Amber Acorn", "Cerulean Bell"}


def fig_boss_1b() -> None:
    """Loss rate per boss blind for the engine 0.4.0 1B-step agent (1,000 JG-Eval v1 games)."""
    h = json.loads((RES / "2026-12-12_v040_big_1B.json").read_text())["hazard_1B"]["per_boss_and_late_losses"]["boss_hazard"]
    df = pd.DataFrame([dict(boss=k, **v) for k, v in h.items()]).sort_values("hazard")
    fig, ax = plt.subplots(figsize=(8, 7.2))
    colors = ["#f47230" if b in SHOWDOWN else "#257de0" for b in df.boss]
    ax.barh(range(len(df)), df.hazard * 100, color=colors, height=0.7)
    for i, (hz, died, n) in enumerate(zip(df.hazard, df.died, df.reached)):
        ax.annotate(f"{hz:.0%}  ({died}/{n})", (hz * 100, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(df)), df.boss, fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("games lost at this boss / games that reached it (%)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#257de0", label="boss blind (antes 1-7)"),
                       Patch(color="#f47230", label="showdown boss (ante 8, the last blind)")],
              loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_title("Where the strongest agent loses: boss blinds (engine 0.4.0, 1B steps)",
                 loc="left", color=TEXT, fontsize=11)
    fig.text(0.01, -0.01,
             "scripts/diagnose_losses.py, 1,000 games, JG-Eval seeds, CPU sampling (45 wins; the JG-Eval run on GPU drew 58 with the same policy). "
             "In brackets: lost / reached;\na rerolled boss counts as reached. Showdown bosses are reached by few games, so their rates are rough. "
             "The Mouth and The Eye restrict hand types; engine 0.5.0 shows those rules.\n"
             "Data: results/2026-12-12_v040_big_1B.json (hazard_1B.per_boss_and_late_losses).",
             color=TEXT2, fontsize=7.5, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "boss_hazard_v040_1B.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_boss_v060_1b() -> None:
    """Loss rate per boss blind for the engine 0.6.0 1B-step agent (1,000 JG-Eval v1 games)."""
    p = RES / "2026-12-13_hazard_v060_1B.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())["boss_hazard"]
    df = pd.DataFrame([dict(boss=k, **v) for k, v in h.items()]).sort_values("hazard")
    fig, ax = plt.subplots(figsize=(8, 7.2))
    colors = ["#f47230" if b in SHOWDOWN else "#257de0" for b in df.boss]
    ax.barh(range(len(df)), df.hazard * 100, color=colors, height=0.7)
    for i, (hz, died, n) in enumerate(zip(df.hazard, df.died, df.reached)):
        ax.annotate(f"{hz:.1%}  ({died}/{n})", (hz * 100, i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(df)), df.boss, fontsize=8.5)
    ax.set_xlim(0, 106)
    ax.set_xlabel("games lost at this boss / games that reached it (%)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#257de0", label="boss blind (antes 1-7)"),
                       Patch(color="#f47230", label="showdown boss (ante 8, the last blind)")],
              loc="lower right", frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_title("Where the engine 0.6.0 1B agent loses: boss blinds (197/1,000 wins)",
                 loc="left", color=TEXT, fontsize=11)
    fig.text(0.01, -0.01,
             "v060_silu_2x256_1B (1B steps, SiLU 256x2, seed 0), scripts/diagnose_losses.py, 1,000 games, Red Deck / White Stake, seed 20261211.\n"
             "In brackets: lost / reached; a rerolled boss counts as reached. Data: results/2026-12-13_hazard_v060_1B.json.",
             color=TEXT2, fontsize=7.5, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "boss_hazard_v060_1B.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_hazard_v060_1b() -> None:
    """Loss rate per ante and blind for the engine 0.6.0 1B-step agent (1,000 games)."""
    p = RES / "2026-12-13_hazard_v060_1B.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["hazard_by_ante_blind"]
    df = pd.DataFrame([dict(key=k, **v) for k, v in d.items()])
    label = df["key"].str.replace("ante ", "A", regex=False).str.replace(" small", "S").str.replace(" big", "B").str.replace(" boss", "★")
    colors = ["#f47230" if "boss" in k else "#257de0" for k in df["key"]]
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    bars = ax.bar(range(len(df)), df["hazard"] * 100, color=colors, width=0.72)
    for b, h in zip(bars, df["hazard"]):
        ax.annotate(f"{h*100:.1f}%" if h < 0.05 else f"{h*100:.0f}%",
                    (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=7.2, color=TEXT)
    ax.set_xticks(range(len(df)), label, rotation=0, fontsize=8)
    ax.set_xlabel("ante and blind (S = Small, B = Big, ★ = Boss)")
    ax.set_ylabel("games lost here / games that reached it (%)")
    ax.set_ylim(0, max(df["hazard"] * 100) + 8)
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#257de0", label="small / big blind"),
                       Patch(color="#f47230", label="boss blind")],
              loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.set_title("Engine 0.6.0 1B hazard by blind: 94% clear Ante 1; boss blinds dominate late losses",
                 loc="left", color=TEXT, fontsize=11)
    fig.text(0.01, -0.02,
             "v060_silu_2x256_1B, 1,000 games (197 wins), Red Deck / White Stake, seed 20261211. Ante 1 Small Blind loss rate is 0.7% (vs 34% on 0.3.1).\n"
             "Data: results/2026-12-13_hazard_v060_1B.json.",
             color=TEXT2, fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "hazard_by_blind_v060_1B.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_progress_all() -> None:
    """Mean ante and win rate across all engine releases 0.3.1 -> 0.6.0 (descriptive progression)."""
    p6_2 = RES / "2026-12-13_v060_silu_2x256_1B.json"
    p6_3 = RES / "2026-12-13_v060_silu_1B.json"
    if not (p6_2.exists() and p6_3.exists()):
        return

    def points(name, cfg=None):
        pts = json.loads((RES / name).read_text())["points"]
        df = pd.DataFrame([p for p in pts if cfg is None or p["cfg"] == cfg])
        return df.groupby("steps", as_index=False).agg(mean_ante=("mean_ante", "mean"), win_rate=("win_rate", "mean"))

    series = [
        ("0.3.1 base (1024 envs, 3 seeds)", "#8c8c8c", points("2026-12-12_ablation_100M.json", "base")),
        ("0.4.0 hand features (1024 envs, 3 seeds)", "#00b894", points("2026-12-12_v040_hand_100M.json")),
        ("0.4.0 1B (512-512-256 tanh, 1 seed)", "#f2a600", points("2026-12-12_v040_big_1B.json")),
        ("0.6.0 1B (256x3 SiLU, 1 seed)", "#257de0", points("2026-12-13_v060_silu_1B.json")),
        ("0.6.0 1B (256x2 SiLU, 1 seed)", "#f47230", points("2026-12-13_v060_silu_2x256_1B.json")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, key, scale, ylabel in [
        (axes[0], "mean_ante", 1, "mean ante reached"),
        (axes[1], "win_rate", 100, "win rate (%)"),
    ]:
        for label, color, df in series:
            ax.plot(df.steps / 1e6, df[key] * scale, "-", color=color, lw=2, marker="o", ms=4.5, mec="white", mew=1.3, label=label)
        ax.set_xscale("log")
        ax.set_xticks([25, 50, 100, 200, 500, 1000], ["25M", "50M", "100M", "200M", "500M", "1B"])
        ax.set_xlim(21, 1550)
        ax.minorticks_off()
        ax.set_xlabel("environment steps (log scale)")
        ax.set_ylabel(ylabel)
    for idx in (-1, -2, -3):
        _, color, df = series[idx]
        last = df.iloc[-1]
        axes[0].annotate(f"{last.mean_ante:.2f}", (last.steps / 1e6, last.mean_ante), xytext=(6, 0),
                         textcoords="offset points", ha="left", va="center", fontsize=8.5, fontweight="bold", color=color)
        axes[1].annotate(f"{last.win_rate:.1%}", (last.steps / 1e6, last.win_rate * 100), xytext=(6, 0),
                         textcoords="offset points", ha="left", va="center", fontsize=8.5, fontweight="bold", color=color)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Joker Guide PPO on Balatro (Red Deck / White Stake): 0.1% → 5.8% → 19.7% wins",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.text(
        0.01, -0.02,
        "JG-Eval v1 (1,000 games) at each saved checkpoint. Descriptive cross-engine progression (observations, actions and network architectures differ across releases).\n"
        "Data: results/2026-12-12_{ablation_100M,v040_hand_100M,v040_big_1B}.json, results/2026-12-13_v060_{silu_1B,silu_2x256_1B}.json.",
        color=TEXT2, fontsize=8, va="top",
    )
    fig.tight_layout()
    fig.savefig(OUT / "progress_all_engines.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(RES / "curves" / "2026-12-12_ablation_curves.csv")
    fig_round2(curves)
    fig_round1(curves)
    fig_hazard()
    fig_progress()
    fig_boss_1b()
    fig_boss_v060_1b()
    fig_hazard_v060_1b()
    fig_progress_all()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
