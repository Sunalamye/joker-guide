# Joker Guide Engine 0.9.0 Release Notes & Reproduction Guide

[繁體中文版本](RELEASE_0.9.0.zh-TW.md) · [README](../README.md) · [Hugging Face Hub (`v090_release/`)](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v090_release)

![Engine 0.9.0 Hero](figures/progress_v090_hero.svg)

## Summary of Changes in Engine 0.9.0

Engine **0.9.0** keeps the exact 0.8.0 observation & action mask dimensions (`compact_obs = 608`, `action_mask = 78`) so 0.8.0 checkpoints transfer seamlessly, while adding four major capabilities and a full mutation-testing audit:

1. **Smart Consumable Auto-Targeting (`--smart-tarot` / `smart_consumable_target: bool`, default `false`)**:
   - Unlocks all 18 hand-targeted Tarots & Spectrals (`Death` with legal hand-position swap, `The Chariot`, `Justice`, `The Hanged Man`, `Strength` Q→K while protecting Kings, `The Devil`, `The Tower`, `The Empress`, `The Hierophant`, `The Magician`, `The Lovers`, Suit Tarots, `Deja Vu`, `Cryptid`, `Trance`, `Medium`, `Talisman`, `Aura`) inside pure-macro mode (`--disable-action-types 0 1 2`) when `selected_mask == 0`, while respecting manual selections whenever `selected_mask != 0`.
2. **Endless Mode Training (`--endless`) & Official Ante 38→39 `naneinf` Clear**:
   - `EnvState::advance_ante()` returns `false` (official Endless Clear) upon beating Ante 38 Boss (entering Ante 39 `naneinf`), and raises the episode step cap to `MAX_STEPS * 4` (`6,000`) in Endless Mode.
   - Added Plasma Deck balancing formula `((chips + mult) / 2)^2`, `Triboulet`, `Sock and Buskin`, `Hack`, `Dusk`, `Bloodstone`, and low-card High Card preservation for `Baron` + Steel Kings inside `play_best.rs`.
   - Added reward configs `configs/reward/endless_climb.json` and `configs/reward/gold_climb.json`.
3. **Eliminated Gold Stake `SELECT` Stalling (`--disable-action-types 0 1 2 --relevant-heads --smart-tarot`)**:
   - Lifted Gold Stake win rate by **8.2×–8.6×** over Engine 0.8.0 (`0.1%` stalled at `mean_len = 909`) with zero stalling (`mean_len = 110–126`), reaching **mean Ante 4.83** (**98.1% Ante ≥ 2**) on Plasma Gold Stake and **peak 1.3%** on Red Gold Stake.
4. **Full `cargo-mutants 27.1.0` Mutation Testing (`v0.6.0..exp/engine-09`)**:
   - Core engine (`scoring.rs`, `action_mask.rs`, `info.rs`, `state.rs`, `step.rs`, 82 mutants): **80/80 non-equivalent mutants killed (100%)** after adding 10 targeted spec tests in `rust-engine/src/service/v09_tests.rs` (total **425/425** Rust unit & property tests green).
   - Structural `play_best.rs` functions (`is_xmult_slot`, `optimize_joker_order`, `next_k_subset`, `smart_discard_best_mask`): dead `if mask == 0` branch pruned (99 → 97 mutants), **80/97 killed** with the remaining 17 verified equivalent or monotonic heuristic weight-scale mutants. See [MUTATION_TESTING.md](MUTATION_TESTING.md).

---

## Headline Results (All Unseen-Seed Audited)

### 1. White Stake (`--smart-tarot`, Red Deck) — All-Time JG-Eval v1 & Stochastic Peaks

| Checkpoint | `seed=1000001` (det) | `seed=1000001` (stoch) | `seed=20261211` (det / stoch) | `seed=20260707` | `seed=7777777` | `seed=9999999` | **5-Seed 5,000-Game Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v090_white_smart_tarot_200M/ckpt_150011904.pt` | **70.2%** (`ante 7.40`) | **68.8%** (+1.8 pp vs 0.8.0!) | **68.6%** / 66.1% | 67.8% | 69.8% | 67.4% | **68.76%** |

### 2. Endless Mode (1,024 Games, Deterministic, Red vs Plasma Deck)

![Endless Mode Red vs Plasma](figures/v090_endless_red_vs_plasma.png)

| Model | Deck | Ante ≥ 8 | Ante ≥ 9 (Win) | Ante ≥ 10 | Ante ≥ 11 | **Max Ante** | **Max Single-Hand Score** | P95 Single-Hand | Mean Ante |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Engine 0.8.0 Champ (0 Endless train) | Red | 70.1% | ~68% | 51.0% | ~8.0% | 11 | 4,427,691 | ~550,000 | ~8.10 |
| `v090_endless_red_250M` @100M | Red | 73.9% | 63.6% | 51.3% | 14.8% | **12** | **14,889,985** (130.5M total) | 756,167 | 8.55 |
| `v090_endless_red_250M` @150M | Red | **79.9%** | 67.6% | 57.1% | 18.4% | **12** | 5,001,093 | 907,555 | **8.87** |
| `v090_endless_red_250M` @250M | Red | 77.5% | **68.5%** | **57.4%** | **20.4%** (2.5×) | **12** | **8,516,123** | **962,348** | 8.81 |
| `v090_endless_plasma_300M` @250M | Plasma (2×) | 77.2% | 60.0% | 37.7% | 8.4% | **12** (28.8M Boss!) | 2,030,625 | 527,076 | 8.50 |
| `v090_endless_plasma_300M` @300M | Plasma (2×) | **80.9%** | **65.2%** | **42.2%** | **9.0%** | 11 | 1,876,900 (50M peak **5,026,564**) | **551,980** | **8.70** |

### 3. Gold Stake (Hardest Balatro Difficulty, 5-Seed 5,000-Game Audits)

![Gold Stake Comparison](figures/v090_gold_stake_comparison.png)

| Model | Deck / Init | `1000001` | `20260707` | `7777777` | `9999999` | `20261211` | **5-Seed Mean** | **Mean Ante** | **Ante ≥ 2** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Engine 0.8.0 (`v080_gold_stake_200M`) | Red / Full 23 heads | — | — | — | — | 0.1% | 0.10% (stalled) | 1.41 | 29.0% |
| `v090_red_gold_scratch_200M` @150M | Red / From Scratch (PPG=2) | 0.1% | 0.1% | 0.1% | 0.1% | — | 0.10% (4-seed) | 4.15 | 92.7% |
| `v090_gold_terminal_200M` @200M | Red / White→Gold Transfer | 0.4% | **1.3%** | 0.9% | 0.7% | 0.8% | **0.82%** (8.2×) | 4.45 | 93.4% |
| `v090_plasma_gold_terminal_100M` @100M | Plasma / Plasma→Gold Transfer | **1.0%** | 0.6% | 0.7% | **1.0%** | **1.0%** | **0.86%** (8.6×) | **4.83** | **98.1%** |

---

## Reproduction Commands

```bash
# Build Engine 0.9.0 in-process PyO3 extension
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# Evaluate White Stake --smart-tarot Champion (70.2% det / 68.8% stoch)
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt \
  --episodes 1000 --seed 1000001 --deck red --stake white --deterministic

# Evaluate Endless Mode Red Deck Champion (Ante 12 / 20.4% Ante >= 11)
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast v090_release/v090_endless_red_250M/ckpt_250019840.pt \
  --episodes 1000 --seed 1000001 --deck red --stake white --deterministic

# Evaluate Plasma Gold Stake Champion (0.86% 5-seed mean / 4.83 mean Ante)
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v090_release/v090_plasma_gold_terminal_100M/ckpt_100007936.pt \
  --episodes 1000 --seed 1000001 --deck plasma --stake gold --deterministic
```

## Archived Artifacts

All **72** Engine 0.9.0 files (512.9 MB — 8 full training runs, 7 `.safetensors` champion weights, training logs, structured evaluation JSONs, and figures) are archived and **100% LFS SHA-256 verified (45/45)** under [`Soane/joker-guide-checkpoints :: v090_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v090_release), bringing the Hub's verified `SHA256SUMS` manifest to **439 files**.
