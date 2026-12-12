# Evaluation protocol (JG-Eval v1)

Every win rate or "the agent beats the game" claim made about this project uses this protocol, so results from different people and versions can be compared.

## Setup

| Item | Value |
|------|-------|
| Deck / stake | **Red Deck, White Stake** (`--deck red --stake white`), the game's default run and the setting other Balatro bots report on |
| Games | **1,000**: 100 environments × exactly 10 games each |
| Game seeds | `--seed 20261211` (the default of `scripts/eval_compare.py`); per-environment game seeds are drawn from it |
| Policy | stochastic sampling with `torch.manual_seed(20261211)` (default); state it if you use `--deterministic` |
| Episode cap | 1,500 steps (engine `MAX_STEPS`); a capped game counts as not won |

Training never uses this seed stream, so evaluation games are held out from training.

## Command

```bash
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast runs/<name>/ckpt_latest.pt
```

The deck and stake default to the ones stored in the checkpoint; pass `--deck red --stake white` to evaluate a checkpoint trained on another setup under this protocol.

## What to report

1. **Win rate with its Wilson 95% confidence interval** (`win_rate`, `win_rate_ci95`) — the primary metric.
2. Mean ante and the share of games reaching ante ≥ 2 / ≥ 3 — progress before the agent wins.
3. The engine version (git commit) and the checkpoint's training steps.

Mean return is printed too, but it depends on the reward config, so it is only comparable between runs that use the same config.

To see *where* a checkpoint loses (ante and blind, score vs. target, plays and discards left, action mix), run `scripts/diagnose_losses.py --fast <checkpoint>` with the same seed.

## Comparing training methods

A single training run is not enough: runs with different seeds can differ a lot. To claim that one method is better than another, train **at least 3 seeds per method**, evaluate each with this protocol, and report the per-seed win rates plus their mean or interquartile mean with a bootstrap confidence interval (see Agarwal et al., "Deep RL at the Edge of the Statistical Precipice", NeurIPS 2021, and the `rliable` library).

## Simulator vs. real game

All numbers from this protocol are **simulator** numbers. From engine 0.3.0 the rules were audited item by item against the game's 1.0.1o code ([AUDIT_FULL.md](AUDIT_FULL.md)), but games have not yet been replayed in the live game. Report real-game results separately and label them as such. Results are only comparable within one engine release (major.minor); every results file records the engine version.
