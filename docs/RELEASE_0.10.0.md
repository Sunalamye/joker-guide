# Joker Guide Engine 0.10.0 Release Notes & Reproduction Guide

[繁體中文版本](RELEASE_0.10.0.zh-TW.md) · [README](../README.md) · [Hugging Face Hub (`v0100_release/`)](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v0100_release)

![Engine 0.10.0 Hero](figures/progress_v0100_hero.svg)

## Summary of Changes in Engine 0.10.0

Engine **0.10.0** preserves the exact `0.8.0–0.9.0` observation and action-mask layout (`compact_obs = 608`, `action_mask = 78`) so checkpoints transfer cleanly, while delivering six major upgrades across Rust rules, training throughput/stability, exact paired statistics, and controlled architecture ablations:

1. **Zero-Allocation Fast Path & Forced-Action Auto-Advance (`--auto-forced`)**:
   - `write_action_mask_bool` eliminates per-step `Vec<f32>` allocations in PyO3 (`rust-engine/src/service/action_mask.rs`).
   - `step_env_info_fast` skips unused `EnvInfo` shaping features (`flush_potential`, `straight_potential`, `shop_quality_score`) whenever their `RewardConfig.scale` weights are zero (`rust-engine/src/service/info.rs`).
   - Optional `auto_forced` (`--auto-forced`) automatically advances unambiguous single-legal-choice states (`CASH_OUT`, unskippable Boss `SELECT_BLIND`), cutting mean episode decision length by **13.6%–19.2%** (`167.1 → 145.3` / `135.9` steps) and lifting effective raw-step throughput on Colab T4 to **~155–168k raw steps/s** (~110–120k decision-steps/s).
2. **100% Legal Balatro 1.0.1o Grandmaster Rules (`play_best.rs` & `step.rs`)**:
   - **`Brainstorm` slot-0 + dual `Blueprint`+`Brainstorm` chaining** (`aim_copiers_at`), plus phase-aware switching (`JokerPhase::{SelectBlind, FirstDiscard, PlayDna, ShopEnd}` for `Burglar`, `Riff-Raff`, `Cartomancer`, `Marble Joker`, `Burnt Joker`, `DNA`, `Perkeo`, and rightmost `Ceremonial Dagger`).
   - **Pre-play legal hand ordering** (`optimize_hand_order_for_mask`): leftmost face card for `Photograph + Hanging Chad`, `+Mult` cards left of `Glass`/`Polychrome`, and held `Shoot the Moon`/`Raised Fist` left of `Steel`/`Baron`.
   - **Protection & scaling rules**: `DNA` Hand-1 single-card cloning, `Ride the Bus` face-card preservation, `Obelisk` most-played avoidance, `The Ox` / `The Tooth` Boss avoidance, plus suit-index fixes for `Blackboard` (Spades `0`/Clubs `3`) and `Bloodstone` (Hearts `2`).
3. **40-Bucket Adaptive Multilevel Splitting (AMS) Frontier Archive**:
   - Replaces flat archive sampling with a 40-bucket frontier archive weighted quadratically (`∝ (rank + 1)^2`) toward the highest achieved Antes in Endless Mode and multi-stake curricula.
4. **Survival Hazard Auxiliary Head, FP16 Stability & Hard Finite Save Gate (`fast_ppo.py`)**:
   - Right-censored 8-Ante discrete-time survival hazard auxiliary head (`--hazard-coef`), using PPG-style detached `encoder` features (`with torch.no_grad()`) and excluded from `GraphedUpdate.params`.
   - Dynamic FP16 loss scaling clamped to `[1.0, 2^24]` (preventing both underflow/overflow NaNs during 100M+ step runs) and a hard `torch.isfinite` guard inside `save()` that refuses to persist any corrupted checkpoint.
   - Cross-`value_mode` `--init-weights` transfer (MSE ↔ HL-Gauss).
5. **Exact Per-Seed CRN Evaluation (`eval_compare.py`)**:
   - Fixes completion-order seed misalignment by explicitly batching deterministic per-episode seeds (`env.reset(seeds=batch)`) and strictly aligning episodes by `seed` ID before computing Paired Bootstrap 95% CIs and exact two-sided McNemar's tests (`--save-per-ep`, `--compare-to`).
6. **Full `cargo-mutants 27.1.0` Core Diff Audit (`v0.9.0..exp/engine-010`)**:
   - **53/53 core viable mutants killed (100.0%, 0 missed: 52 caught + 1 infinite-recursion timeout)** across `action_mask.rs`, `info.rs`, and `step.rs` after pruning 7 redundant guards in `step.rs` and adding `v010_tests.rs` (**437/437** Rust tests & **50/50** Python tests green). See [MUTATION_TESTING.md](MUTATION_TESTING.md).

---

## Headline Results (100% Exact-CRN & Unseen-Seed Audited)

### 1. White Stake Controlled Value-Head Ablation (`MSE` vs `HL-Gauss + Hazard`, Red Deck, 5,000 Unseen Games)

| Checkpoint | Value Head | `1000001` | `20261211` | `20260707` | `7777777` | `9999999` | **5-Seed Mean** | Mean Len | Exact CRN vs 0.9.0 (`s1000001`, 67.0%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v010_white_red_mse_100M` | **MSE (`γ=0.997`)** | **68.40%** | **66.70%** | **69.10%** | **68.10%** | **70.40%** *(all-time peak!)* | **68.54%** | **145.3** (-13.6%) | `+1.40 pp` (`[-2.40, +5.20]`, McNemar `p=0.5049`) |
| `v010_white_red_clean_100M` | HL-Gauss + frozen Hazard `0.15` | 64.10% | 62.50% | 65.00% | 66.10% | 67.10% | 64.96% | **135.9** (-19.2%) | `-2.90 pp` (`[-6.70, +0.90]`, McNemar `p=0.1567`) |
| `v010_white_red_100M` *(unfrozen)* | HL-Gauss + unfrozen Hazard `0.15` | 66.00% | 66.20% | 64.20% | 64.60% | 64.70% | 65.14% | 133.9 (-19.9%) | `-2.10 pp` (`[-6.10, +2.00]`, McNemar `p=0.3398`) |

> **Key Ablation Finding**: On bounded Welford-normalized `terminal_focus` rewards, continuous **MSE** beats 51-bin **HL-Gauss** by **+3.58 pp** across 5,000 games (`68.54%` vs `64.96%`, peak **`70.40%`** on `seed=9999999`), because Welford compresses returns into `[-0.3, +1.8]`, utilizing only ~10 coarse HL-Gauss bins. Conversely, HL-Gauss stabilizes unbounded/heavy-tailed Endless Mode (`0.6%` Ante ≥ 12) and multi-stake curricula.

### 2. 5-Stage Plasma Stake Curriculum (`256×2 MLP`, `HL-Gauss + Hazard 0.15`, 100% NaN-Free)

| Stage | Stake | Run (Steps) | Win Rate (`s1000001`) | 95% CI | Mean Ante | Ante ≥ 2 | Ante ≥ 3 | Mean Len | Notes |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| 1 | Black | `s1_black_60M` (60M) | **14.20%** | `[12.17, 16.50]` | **5.99** | **99.8%** | **95.5%** | 119.1 | Eternal Jokers |
| 2 | Blue | `s2_blue_60M` (60M, AMS) | **15.00%** | `[12.92, 17.35]` | **5.82** | 98.2% | 93.5% | 112.7 | −1 Discard |
| 3 | Purple | `s3_purple_80M_v2` (80M, AMS) | **4.00%** | `[2.95, 5.40]` | **5.28** | 98.2% | 93.9% | 102.5 | 3× blind scaling; clean `--dynamic-loss-scale` restart |
| 4 | Gold | `s4_gold_ams_120M` (120M, AMS) | **0.70%** | `[0.34, 1.44]` | 4.60 | 98.4% | 93.1% | 82.0 | CRN vs 0.9.0 `+0.20 pp` (`p=0.7539`) |
| 5 | Gold | `s5_gold_term_100M` (100M, fresh) | **0.50%** *(5-seed mean **0.70%**)* | `[0.21, 1.17]` | **4.74** | **98.3%** | 92.0% | 102.2 | 5-seed: `0.5 / 0.7 / 0.6 / 0.9 / 0.8%` |

### 3. Endless Mode 40-Bucket AMS (`HL-Gauss`, 1,024 Games, `seed=1000001`, Deterministic)

| Model | Deck | Ante ≥ 8 | Ante ≥ 10 | Ante ≥ 11 | **Ante ≥ 12** | **Max Ante** | **Max Single-Hand Score** | P95 Single-Hand | Mean Ante |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v090` on `0.10.0` (zero-shot) | Red | 77.7% | 58.2% | 18.4% | 0.1% | 12 | 8,994,119 | 850,836 | 8.77 |
| `v010_endless_red_ams_150M` @100M | Red | 72.9% | 48.2% | 12.0% | 0.2% | 12 | 7,085,272 | 608,803 | 8.49 |
| `v010_endless_red_ams_150M` @150M | Red | 77.0% | 55.1% | 16.8% | **0.6% (6× vs 0.9.0!)** | **12** | **9,378,281** | 849,469 | 8.74 |
| `v090` on `0.10.0` (zero-shot) | Plasma (2×) | 78.6% | 40.3% | 8.3% | 0.1% | 12 | 2,122,849 | 555,846 | 8.64 |
| `v010_endless_plasma_ams_150M` @50M | Plasma (2×) | 75.7% | 37.7% | **9.3% (new Plasma record!)** | 0.0% | 11 | **5,499,025 (new Plasma record!)** | 507,729 | 8.53 |
| `v010_endless_plasma_ams_150M` @100M | Plasma (2×) | 73.1% | 35.1% | 8.6% | 0.0% | 11 | 2,108,304 | **592,208 (new Plasma record!)** | 8.40 |

### 4. Architecture Audit: Flat MLP vs DeepSets 512 vs Entity Self-Attention Transformer

![Engine 0.10.0 Ablation and Architecture Audit](figures/v0100_ablation_and_arch.png)

| Architecture | Params | T4 Decision-Steps/s | Task (Steps, From Scratch / AMS) | Win Rate | Mean Ante | Ante ≥ 2 | Takeaway |
|---|---:|---:|---|---:|---:|---:|---|
| Flat `256×2 MLP` | 1.12M | **118k** | Plasma Blue (60M curriculum) / Gold (120M) | 15.0% / 0.70% | 5.82 / 4.74 | 98.2% / 98.3% | Fast baseline; hits representational ceiling at Purple→Gold |
| `DeepSets 512×2` | 1.80M | 48.1k | Plasma Blue (30M scratch) → Gold (60M AMS) | 4.70% / **0.00%** | 5.17 / 4.55 | 97.3% / 98.6% | Additive sum-pooling loses pairwise shop-vs-joker identity on Gold (`p=0.0625`) |
| `Entity Self-Attention` (2L Pre-LN) | **0.81M** | 10.7k | Red White (**5M scratch probe**) | **0.30%** | **4.78** | **97.5%** | **~4× early sample efficiency** vs MLP, 11× slower per step → motivates **Event-Driven Shop-Only Entity Transformer** in `0.11.0` |

---

## Reproduction Commands

```bash
# Build Engine 0.10.0 in-process PyO3 extension
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# Exact per-seed CRN evaluation of White Stake MSE Champion (70.40% peak on seed=9999999, 68.54% 5-seed mean)
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v0100_release/v010_white_red_mse_100M/ckpt_100007936.pt \
  --episodes 1000 --seed 9999999 --deck red --stake white --deterministic

# Paired CRN statistical comparison (Paired Bootstrap 95% CI + exact McNemar's test)
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast v0100_release/v010_white_red_mse_100M/ckpt_100007936.pt \
  --episodes 1000 --seed 1000001 --deck red --stake white --deterministic \
  --compare-to v0100_release/evals/base_white_red_1000001_perep.json

# Evaluate Endless Mode Red Deck 40-Bucket AMS (0.6% Ante >= 12, 9.38M single hand)
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast v0100_release/v010_endless_red_ams_150M/ckpt_150011904.pt \
  --episodes 1024 --seed 1000001 --deck red --stake white --deterministic
```

## Archived Artifacts

All **124** Engine 0.10.0 files (330.0 MB — 12 clean training runs with 0 NaN tensors, 12 `.safetensors` weights, 16 logs, 72 exact-CRN & per-episode evaluation JSONs, and 3 figures) are archived and **100% LFS SHA-256 verified (34/34 LFS + 90 git files)** under [`Soane/joker-guide-checkpoints :: v0100_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v0100_release), bringing the Hub's verified `SHA256SUMS` manifest to **563 files**.
