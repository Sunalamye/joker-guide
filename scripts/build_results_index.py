#!/usr/bin/env python3
"""Rebuild results/index.csv: one row per evaluated training run, from results/*.json.

File shapes read:
  * a single run: top-level "run", "setup", "eval"
  * an experiment: top-level "experiment", "configs", "runs" (one entry per config and seed,
    with its eval metrics)
  * an experiment with learning curves: as above plus "points" (one entry per config, seed and
    evaluation step); then every point is a row and "runs" only adds the SPS
Other JSON files in results/ (diagnostics such as hazard tables) are listed as skipped.

Usage:
  python scripts/build_results_index.py          # write results/index.csv
  python scripts/build_results_index.py --check  # fail if index.csv is out of date (CI)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INDEX = RESULTS / "index.csv"

COLUMNS = [
    "file",
    "experiment",
    "config",
    "seed",
    "date",
    "engine_version",
    "deck",
    "stake",
    "timesteps",
    "train_seconds",
    "sps",
    "eval_games",
    "win_rate",
    "win_rate_ci95_lo",
    "win_rate_ci95_hi",
    "mean_ante",
    "ante_ge2",
    "ante_ge3",
    "mean_return",
    "artifacts_saved",
]


def _num(x):
    return "" if x is None else x


def _rows_single(name: str, d: dict) -> list[dict]:
    s, e = d.get("setup", {}), d.get("eval", {})
    ci = e.get("win_rate_ci95") or [None, None]
    return [
        {
            "file": name,
            "experiment": d["run"],
            "config": s.get("reward_config", ""),
            "seed": s.get("seed", ""),
            "date": d.get("date", ""),
            "engine_version": d.get("engine_version", ""),
            "deck": e.get("deck", s.get("deck", "")),
            "stake": e.get("stake", s.get("stake", "")),
            "timesteps": s.get("timesteps", ""),
            "train_seconds": "",
            "sps": _num(s.get("end_to_end_sps")),
            "eval_games": _num(e.get("episodes")),
            "win_rate": _num(e.get("win_rate")),
            "win_rate_ci95_lo": _num(ci[0]),
            "win_rate_ci95_hi": _num(ci[1]),
            "mean_ante": _num(e.get("mean_ante")),
            "ante_ge2": _num(e.get("ante>=2")),
            "ante_ge3": _num(e.get("ante>=3")),
            "mean_return": _num(e.get("mean_return")),
            "artifacts_saved": "yes" if d.get("artifacts") else "no",
        }
    ]


def _timesteps(common: str) -> str:
    parts = common.split()
    if "--timesteps" in parts:
        return parts[parts.index("--timesteps") + 1]
    return ""


def _flag(common: str, flag: str, default: str) -> str:
    parts = common.split()
    return parts[parts.index(flag) + 1] if flag in parts else default


def _rows_experiment(name: str, d: dict) -> list[dict]:
    common = d.get("common", "")
    saved = d.get("artifacts", "")
    saved = "no" if (not saved or str(saved).startswith("none")) else "yes"
    sps = {(r["cfg"], r["seed"]): r.get("sps", r.get("final_sps")) for r in d["runs"]}
    entries = d.get("points") or d["runs"]
    rows = []
    for r in entries:
        rows.append(
            {
                "file": name,
                "experiment": d["experiment"],
                "config": r["cfg"],
                "seed": r["seed"],
                "date": d.get("date", ""),
                "engine_version": d.get("engine_version", ""),
                "deck": _flag(common, "--deck", ""),
                "stake": _flag(common, "--stake", ""),
                "timesteps": r.get("steps", _timesteps(common)),
                "train_seconds": _num(r.get("train_seconds")),
                "sps": _num(sps.get((r["cfg"], r["seed"]))),
                # Recorded counts take precedence over the legacy protocol label.
                "eval_games": _num(
                    r.get(
                        "episodes",
                        1000 if "JG-Eval v1" in d.get("eval", "") else None,
                    )
                ),
                "win_rate": _num(r.get("win_rate")),
                "win_rate_ci95_lo": "",
                "win_rate_ci95_hi": "",
                "mean_ante": _num(r.get("mean_ante")),
                "ante_ge2": _num(r.get("ante>=2")),
                "ante_ge3": _num(r.get("ante>=3")),
                "mean_return": _num(r.get("mean_return")),
                "artifacts_saved": saved,
            }
        )
    return rows


def build() -> str:
    rows: list[dict] = []
    for path in sorted(RESULTS.glob("*.json")):
        d = json.loads(path.read_text())
        if "runs" in d and "experiment" in d:
            rows += _rows_experiment(path.name, d)
        elif "run" in d:
            rows += _rows_single(path.name, d)
        else:
            print(
                f"skipped {path.name}: not a training-run record (no 'run' or 'experiment' + 'runs')"
            )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check", action="store_true", help="exit 1 if results/index.csv is stale"
    )
    args = ap.parse_args()
    text = build()
    if args.check:
        if not INDEX.exists() or INDEX.read_text() != text:
            sys.exit(
                "results/index.csv is out of date: run python scripts/build_results_index.py"
            )
        return
    INDEX.write_text(text)
    print(f"wrote {INDEX.relative_to(ROOT)} ({text.count(chr(10)) - 1} runs)")


if __name__ == "__main__":
    main()
