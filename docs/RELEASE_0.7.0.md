# Engine 0.7.0 Release, Reproduction Guide & 69.7% Champion Analysis

[繁體中文版本](RELEASE_0.7.0.zh-TW.md)

Engine 0.7.0 delivers a **3.54× win-rate breakthrough** over Engine 0.6.0's 1B baseline (**19.7% → 69.7%** on JG-Eval v1, Red Deck / White Stake, deterministic; **68.19% mean across 4,000 unseen games** across 4 disjoint seeds; **65.3%** stochastic JG-Eval) while preserving full 608-dim compact observation / 77-dim action-mask compatibility and 100% rule fidelity (**413/413** Rust tests passing).

![Cross-Engine & Stage-2/3 Progression](figures/progress_all_engines.png)

## 1. What Changed in Engine 0.7.0 (`exp/engine-07`)

1. **Boss-legal, Joker & hand-level-aware `PLAY_BEST`** (`rust-engine/src/service/play_best.rs` — `smart_play_best_mask`):
   - Enforces Boss blind legality before scoring: pads to 5 cards with lowest non-Steel cards on **The Psychic**, locks to `first_hand_type` on **The Mouth**, avoids already-played hand types on **The Eye**, respects forced card on **Cerulean Bell**, and soft-avoids **The Ox** hand when cash ≥ $15.
   - Scores candidate hands (High Card through Straight Flush, plus optional Stone-card padding) using upgraded `hand_levels` and active Jokers instead of naive raw card ranks.
2. **Amber-Acorn-safe automatic Joker optimal ordering** (`optimize_joker_order`):
   - Legal free player drag-reordering: `+Chips`/`+Mult` left → Polychrome `+Mult` middle → `×Mult` right → `Ceremonial Dagger` far right, placing `Blueprint` immediately left of the strongest copiable Joker.
   - Completely disabled whenever any Joker has `face_down == true` (100% **Amber Acorn** faithful — zero hidden-state leakage).
3. **Stage-2 fine-tuning infrastructure & sparse terminal rewards**:
   - Added `--init-weights` (loads `.pt` or `.safetensors` weights with fresh optimizer/reward_norm/step=0) and `--critic-warmup-iters` (calibrates `vf_net` + `value_head` before unfreezing the policy) to `python-env/src/joker_env/fast_ppo.py`.
   - Added `configs/reward/terminal_focus.json` (`win_reward=10.0, lose_base=-1.0, blind_clear=0.1, ante_progress=0.1`, all shaping penalties zeroed) and `configs/reward/pure_win.json`.
4. **Optional `--entity-attention` encoder** (`python-env/src/joker_env/encoder.py`):
   - 2-layer Pre-LN SDPA Self-Attention over global `[CTX]` + slot entities (`joker`, `shop`, `pack`, `consumable`, `hand`), CUDA-Graph compatible with compact/full parity test (`python-env/tests/test_methods.py`).

## 2. Step-by-Step Controlled Progression (19.7% → 69.7%)

![Stage-2/3 & Gamma Ablation Curves](figures/progress_v070_curves.png)

| Stage / Run | Engine | Config / Key Change | JG-Eval v1 Win Rate (95% CI) | Mean Ante | Ante≥2 | Ante≥3 |
|---|---|---|---:|---:|---:|---:|
| `v060_silu_2x256_1B` (1B base) | `0.6.0` | default shaping, `γ=0.99` | 19.7% | 6.069 | 94.0% | 89.6% |
| `s2_default_arch5` (150M control) | `0.6.0` | default shaping, `LR=1e-4`, archive | 25.0% | 6.403 | 95.8% | 92.2% |
| `s2_purewin_arch5` (200M) | `0.6.0` | `pure_win.json`, archive | 28.6% | 5.881 | 88.4% | 82.8% |
| `s2_terminal_arch5` (150M) | `0.6.0` | `terminal_focus.json`, archive | 32.3% | 6.617 | 95.0% | 92.2% |
| **`s2_terminal_fresh` (150M)** | **`0.6.0`** | **`terminal_focus.json`, fresh starts** | **37.2%** | 6.571 | 94.1% | 91.1% |
| Zero-shot on Engine 0.7.0 (+0M) | `0.7.0` | same `s2_terminal_fresh` weights | **47.9%** | 7.012 | — | — |
| `v070_s2_g990_200M` (200M control) | `0.7.0` | `terminal_focus`, **`γ=0.99`**, `LR=5e-5` | 52.3% `[49.3, 55.4]` | 7.182 | 97.1% | 95.2% |
| `v070_s2_g995_400M` (350M) | `0.7.0` | `terminal_focus`, **`γ=0.995`**, `LR=5e-5` | **63.6%** `[60.6, 66.5]` | 7.241 | 97.6% | 95.0% |
| **`v070_s3_polish_200M` (100M)** | **`0.7.0`** | **`terminal_focus`, `γ=0.997`, `LR=2e-5`** | **69.7%** `[66.8, 72.5]` | **7.373** | **98.2%** | **96.0%** |

> **Scientific note:** Cross-engine jumps (0.6.0 → 0.7.0) are descriptive because `PLAY_BEST` semantics changed. Within each engine, the reward ablation on 0.6.0 (`37.2%` vs `25.0%` control) and the discount-factor ablation on 0.7.0 (`61.2%` vs `52.3%` at 200M) are controlled single-variable comparisons.

## 3. Multi-Seed Unseen Generalization Audit (4,000 Disjoint Games)

Every episode in `BatchEnv` receives a fresh 64-bit random seed via `r.gen_range(1..u64::MAX)` (and `rng_from_seed(0)` uses `StdRng::from_entropy()`). Evaluating the champion (`v070_s3_polish_200M/ckpt_100007936.pt`) across 4 disjoint 1,000-game seeds confirms zero seed memorization:

| Evaluation Suite | Mode | Games | Win Rate (95% CI) | Mean Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|---:|
| JG-Eval v1 (`seed=20261211`) | deterministic | 1,000 | **69.7%** `[66.8, 72.5]` | 7.373 | 98.2% | 96.0% |
| JG-Eval v1 (`seed=20261211`) | stochastic | 1,000 | **65.3%** `[62.4, 68.2]` | 7.262 | 97.4% | 95.4% |
| Unseen `seed=42` | deterministic | 1,000 | **68.2%** `[65.2, 70.9]` | 7.340 | 97.9% | 95.4% |
| Unseen `seed=999999` | deterministic | 1,000 | **67.9%** `[64.9, 70.7]` | 7.402 | 98.2% | 96.6% |
| Unseen `seed=7777777` | deterministic | 1,000 | **67.0%** `[64.1, 69.8]` | 7.422 | 98.4% | 96.8% |
| **4-Seed Mean** | **deterministic** | **4,000** | **68.19%** | **7.384** | **98.2%** | **96.2%** |

## 4. Champion Behavior & Boss Hazard Analysis (1,024 Games)

![Boss Hazard Reduction](figures/boss_hazard_v070_champion.png)

![Hazard by Blind](figures/hazard_by_blind_v070_champion.png)

- **Survival & Showdown dominance**: **0/1,024 (0.0%)** deaths on Ante 1 Small Blind; **809/1,024 (79.0%)** reach Ante 8 Showdown Boss and **714/809 (88.3%)** win!
- **Boss hazard collapse (0.6.0 1B → 0.7.0 Champion)**:
  - **Violet Vessel**: 87.2% → **36.4%** (−50.8%)
  - **Crimson Heart**: 53.7% → **20.2%** (−33.5%)
  - **Amber Acorn** (face-down faithful): 44.3% → **12.3%** (−32.0%)
  - **Verdant Leaf**: 43.2% → **3.5%** (−39.7%)
  - **The Needle**: 36.1% → **9.3%** · **The Wall**: 27.6% → **5.1%** · **The Mouth**: 25.3% → **7.8%** · **The Eye**: 19.7% → **4.3%** · **The Ox**: 18.2% → **4.2%**
- **Active shop hunting & xMult pivots**: Rerolls jumped to **15.02/game** (`7.59%` of all actions); buys **7.93 Jokers/game**, uses **7.59 consumables/game**, buys **2.63 vouchers/game**. Sells early tempo/econ Jokers (**Ice Cream** ×204, **Chaos the Clown** ×179, **Swashbuckler** ×174, **Golden Joker** ×137) to build xMult/scaling endgames: **Green Joker** (held in 290 wins), **Banner** (263), **Bull** (195), **Abstract Joker** (184), **Ramen** (177), **Bootstraps** (174), **Throwback** (171, paired with 4.46 skips/win), **Card Sharp** (155, paired with 45.6% Pair + **Mercury** ×1,409). Economy powered by **The Hermit** (×1,084), **Temperance** (×956), and vouchers **Grabber** (375), **Overstock** (310), **Director's Cut** (308).

## 5. Reproduction & Hugging Face Hub Artifacts

All checkpoints, `.safetensors` weights, logs, eval JSONs, diagnostics, and figures are published and SHA-256 verified at [`Soane/joker-guide-checkpoints`](https://huggingface.co/Soane/joker-guide-checkpoints) (`SHA256SUMS`: 311 total entries):

- **Champion weights**: `v070_stage2_stage3/v070_s3_polish_200M/model.safetensors` (`sha256: 2402a9191969cf624ee851866150f12cc8945cd8070f2881e077b25e757a8ae3`)
- **Champion full checkpoint**: `v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt`

```bash
# 1. Build Engine 0.7.0
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install --force-reinstall /tmp/wheels/joker_core-*.whl && cd ../..

# 2. Download & evaluate the 69.7% champion on JG-Eval v1 (1,000 games)
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Soane/joker-guide-checkpoints', 'v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt'))"
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast <path/to/ckpt_100007936.pt> --episodes 1000 --seed 20261211 --deterministic

# 3. Reproduce Stage-2 (γ=0.995) + Stage-3 (γ=0.997) fine-tuning from v060_stage2/s2_terminal_fresh/ckpt_150011904.pt
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy --seed 0 \
  --init-weights <s2_terminal_fresh_ckpt_150011904.pt> --reward-config configs/reward/terminal_focus.json \
  --gamma 0.995 --learning-rate 5e-5 --ent-coef 0.02 --ent-final 0.008 --critic-warmup-iters 80 \
  --timesteps 400000000 --save-interval 50000000 --out runs/v070_s2_g995
```
