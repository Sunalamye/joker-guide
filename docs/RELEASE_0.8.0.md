# Engine 0.8.0 Release, 40× Faster From-Scratch Speedrun & Endless Mode (Ante 11 / 4.43M Hand)

[繁體中文版本](RELEASE_0.8.0.zh-TW.md)

Engine 0.8.0 delivers three major milestones in one release while keeping **414/414** Rust tests and **15/15** Python tests green:

1. **40× Faster From-Scratch Learning (`v080_scratch_macro_100M`)**: starting from **random initialization (0 pretraining)** with `PLAY_BEST` + `DISCARD_BEST` (`--disable-action-types 0 1 2 --relevant-heads`), `terminal_focus.json`, `γ=0.995`, Cosine LR, and PPG auxiliary critic epochs:
   - **25M steps (2.5 min on L4)**: **20.5% wins** (`ante 6.011`) — already beating the 1B-step Engine 0.6.0 baseline (19.7%, 62 min) in **40× fewer steps**!
   - **50M steps (5 min)**: **41.0% wins** (`ante 6.621`, `Ante≥2 96.5%`)
   - **100M steps (10 min)**: **47.9% wins** (`[44.9, 51.0]`, `ante 6.869`, `Ante≥2 95.7%`, `Ante≥3 92.7%`)
2. **New 4-Seed Generalization Record (`v080_boss_arch6_200M`)**: **69.65% deterministic mean across 4,000 unseen games** (**70.1% peak** on unseen `seed=7777777`, **67.0% stochastic** on JG-Eval v1, up +1.46% det / +1.7% stoch over Engine 0.7.0) with ultra-tight `69.4%–70.1%` spread across all 4 seeds.
3. **Endless Mode Breakthrough (Zero Endless Training!)**: evaluating the 0.8.0 Champion across 1,000 Endless Mode games (`scripts/eval_endless.py`, `BatchEnv(endless=True)`):
   - **Median Endless Ante: `10.0`** (`53.4%` reach Ante 10+, `68.2%` reach Ante 9+, `8.7%` reach **Ante 11**!)
   - **Highest Single-Hand Score: `4,427,691` chips** (run total `28,304,433`; p95 single hand `437,128`)
4. **+27% End-to-End Throughput (`272.3k FPS` on L4)**: eliminated redundant `smart_play_best_mask` calls inside `action_mask.rs` and added O(m) flush/straight feasibility pruning, cutting Rust `env` step time from 75–80ms down to **42.6–45.8ms**.

![From-Scratch 40× Speedrun](figures/v080_speedrun_vs_1B.png)

![Endless Mode Beyond Ante 8](figures/v080_endless_mode.png)

## 1. Engine 0.8.0 Changes (`exp/engine-08`)

- **Pruned `smart_play_best_mask` + O(1) `PLAY_BEST` mask check** (`rust-engine/src/service/play_best.rs`, `action_mask.rs`): skips the `C(10,5)=252` scan whenever O(m) suit/rank checks prove neither Flush nor Straight is possible; checks `!state.hand.is_empty()` directly in `action_mask_from_state`.
- **`ACTION_TYPE_DISCARD_BEST = 18`** (`ACTION_TYPE_COUNT = 19`, `ACTION_MASK_SIZE = 78`): `smart_discard_best_mask` protects `Steel` / `Gold` / `Blue Seal`, `Baron` Kings, `Shoot the Moon` Queens, pairs/trips/quads, and 4-card flush draws while **prioritizing discarding `Purple Seal` (free Tarot)** and lowest junk cards (respecting Cerulean Bell `c.forced`).
- **`fast_ppo.py` upgrades**: `--lr-schedule cosine --lr-final`, seamless 0.6/0.7 → 0.8 `action_head` weight transfer (`77 → 78` with zero-init row 18 for `DISCARD_BEST`).
- **PyO3 Endless Mode (`BatchEnv(..., endless=True)`)** & `scripts/eval_endless.py`.

## 2. All Engine 0.8.0 Experiments (JG-Eval v1, 1,000 Games, Deterministic)

| Run | Stake | Init / Key Flags | Throughput | Best JG-Eval Win Rate (95% CI) | Mean Ante |
|---|---|---|---:|---:|---:|
| **`v080_scratch_macro_100M`** | White | **From scratch (0 pretrain)**, `--disable-action-types 0 1 2 --relevant-heads`, `γ=0.995`, Cosine LR, PPG=2 | 168.9k | **47.9%** `[44.9, 51.0]` (25M: 20.5% / 50M: 41.0%) | 6.869 |
| `v080_champ_s4_300M` | White | 0.7.0 69.7% transfer, `γ=0.997`, Cosine LR `3e-5→5e-6` | **272.3k** | **69.0%** `[66.1, 71.8]` (train stoch peak 72.5%) | 7.335 |
| **`v080_boss_arch6_200M`** | White | Ante≥6 Boss archive (`p=0.3`), `γ=0.997`, Cosine LR `1.5e-5→3e-6` | 262.2k | **69.4%** `[66.5, 72.2]` (**4-seed mean 69.65%**, peak **70.1%**) | 7.314 |
| `v080_gold_stake_200M` | **Gold** | Transfer from White champion, full 23 heads, `terminal_focus` | 264.1k | 0.1% (`ante 3.55`, `a2 94.3%`, `a3 84.1%`) — *negative finding: 0% initial win rate + enabled `SELECT` caused stall (`len=909`); macro-only + shaped warmup needed for Gold Stake* | 3.549 |

## 3. 4-Seed Unseen Generalization Audit (4,000 Disjoint Games)

| Evaluation Suite | Mode | Win Rate | Mean Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|
| JG-Eval v1 (`seed=20261211`) | deterministic | **69.4%** | 7.314 | 97.2% | 95.0% |
| JG-Eval v1 (`seed=20261211`) | stochastic | **67.0%** | 7.382 | 97.5% | 96.2% |
| Unseen `seed=42` | deterministic | **69.4%** | 7.377 | 97.0% | 95.0% |
| Unseen `seed=999999` | deterministic | **69.7%** | 7.393 | 98.3% | 96.5% |
| Unseen `seed=7777777` | deterministic | **70.1%** | 7.307 | 97.0% | 94.5% |
| **4-Seed Mean (4,000 games)** | **deterministic** | **69.65%** | **7.348** | **97.4%** | **95.3%** |

## 4. Endless Mode Results (1,000 Games, Zero Endless Training)

| Model | Mean Ante | Median Ante | Max Ante | Ante 9+ | Ante 10+ | Ante 11+ | Max Single-Hand Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v080_boss_arch6_200M` (Champion)** | **8.649** | **10.0** | **11** | **68.2%** | **53.4%** | **8.7%** (89/1024) | **4,427,691** (total 28.3M) |
| `v080_scratch_macro_100M` (10 min scratch) | 7.585 | 8.0 | **11** | 46.9% | 27.6% | 1.7% (17/1024) | **1,170,058** (total 5.7M) |

## 5. Reproduction & Hugging Face Hub Artifacts

All Engine 0.8.0 checkpoints, `.safetensors` weights, logs, evals, Endless Mode benchmarks, diagnostics, and figures are published and SHA-256 verified at [`Soane/joker-guide-checkpoints`](https://huggingface.co/Soane/joker-guide-checkpoints) under `v080_release/`:

- **Champion weights**: `v080_release/v080_boss_arch6_200M/model.safetensors` (`sha256: ad5193b58049409cd6fa4a1515e4bd215e83085e5178a98854f59b039f699799`)
- **100M From-Scratch Speedrun weights**: `v080_release/v080_scratch_macro_100M/model.safetensors` (`sha256: a4e0673ca4ce2ca91dd9621983556744640af497894946526161a4895c7fd4bb`)

```bash
# Build Engine 0.8.0
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# Reproduce 10-minute 100M from-scratch speedrun (25M=20.5%, 50M=41.0%, 100M=47.9%)
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy --seed 0 \
  --disable-action-types 0 1 2 --relevant-heads --reward-config configs/reward/terminal_focus.json \
  --gamma 0.995 --learning-rate 5e-4 --lr-schedule cosine --lr-final 3e-5 --ent-coef 0.04 --ent-final 0.005 \
  --ppg-aux-epochs 2 --timesteps 100000000 --save-interval 25000000 --out runs/v080_scratch_100M

# Run 1,000-game Endless Mode benchmark
PYTHONPATH=python-env/src python scripts/eval_endless.py --fast <ckpt_200015872.pt> --episodes 1000 --deterministic
```
