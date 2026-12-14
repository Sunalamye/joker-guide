# Historical Engine 0.7.0: release, evaluation, and policy analysis

[繁體中文版本](RELEASE_0.7.0.zh-TW.md)

**Historical release.** See **[Engine 0.8.0](RELEASE_0.8.0.md)** for the 0.8 GitHub release; this page preserves the 0.7 results and version-specific loading instructions.

Engine 0.7.0's `v070_s3_polish_200M/ckpt_100007936.pt` recorded **714 / 1,024 wins (69.7%)** on evaluation seed `20261211`. Across four deterministic evaluation seed streams, the same checkpoint recorded **2,793 / 4,096 wins (68.1884765625%, rounded to 68.19%)**. Separate stochastic evaluation recorded **669 / 1,024 wins (65.3%)**. These are simulator measurements from one trained checkpoint, not four independent training runs.

The release retained 608-dimensional compact observations and a 77-entry action mask, and reported **413/413 Rust tests passing**. Passing these tests supports the checked behavior; it does not prove complete rule fidelity or equivalence to the live game. See the [original result records](../results/2026-12-13_v070_stage2_stage3.json).

![Cross-Engine & Stage-2/3 Progression](figures/progress_all_engines.png)

## 1. What Changed in Engine 0.7.0 (`exp/engine-07`)

1. **Boss-legal, Joker & hand-level-aware `PLAY_BEST`** (`rust-engine/src/service/play_best.rs` — `smart_play_best_mask`):
   - Enforces Boss blind legality before scoring: pads to 5 cards with lowest non-Steel cards on **The Psychic**, locks to `first_hand_type` on **The Mouth**, avoids already-played hand types on **The Eye**, respects forced card on **Cerulean Bell**, and soft-avoids **The Ox** hand when cash ≥ $15.
   - Scores candidate hands (High Card through Straight Flush, plus optional Stone-card padding) using upgraded `hand_levels` and active Jokers instead of naive raw card ranks.
2. **Automatic Joker ordering with a face-down guard** (`optimize_joker_order`):
   - Legal free player drag-reordering: `+Chips`/`+Mult` left → Polychrome `+Mult` middle → `×Mult` right → `Ceremonial Dagger` far right, placing `Blueprint` immediately left of the strongest copiable Joker.
   - Automatic reordering is disabled whenever any Joker has `face_down == true`, including **Amber Acorn**. This guard limits this heuristic's use of hidden Joker identities; it is not a proof of all information-flow properties.
3. **Stage-2 fine-tuning infrastructure & sparse terminal rewards**:
   - Added `--init-weights` (loads `.pt` or `.safetensors` weights with fresh optimizer/reward_norm/step=0) and `--critic-warmup-iters` (calibrates `vf_net` + `value_head` before unfreezing the policy) to `python-env/src/joker_env/fast_ppo.py`.
   - Added `configs/reward/terminal_focus.json` (`win_reward=10.0, lose_base=-1.0, blind_clear=0.1, ante_progress=0.1`, all shaping penalties zeroed) and `configs/reward/pure_win.json`.
4. **Optional `--entity-attention` encoder** (`python-env/src/joker_env/encoder.py`):
   - 2-layer Pre-LN SDPA Self-Attention over global `[CTX]` + slot entities (`joker`, `shop`, `pack`, `consumable`, `hand`), CUDA-Graph compatible with compact/full parity test (`python-env/tests/test_methods.py`).

## 2. Historical progression and configuration comparisons

![Historical Stage-2/3 training curves](figures/progress_v070_curves.png)

| Stage / Run | Engine | Config / Key Change | Recorded win rate (95% CI) | Mean Ante | Ante≥2 | Ante≥3 |
|---|---|---|---:|---:|---:|---:|
| `v060_silu_2x256_1B` (1B base) | `0.6.0` | default shaping, `γ=0.99` | 19.7% | 6.069 | 94.0% | 89.6% |
| `s2_default_arch5` (150M reference) | `0.6.0` | default shaping, `LR=1e-4`, archive | 25.0% | 6.403 | 95.8% | 92.2% |
| `s2_purewin_arch5` (200M) | `0.6.0` | `pure_win.json`, archive | 28.6% | 5.881 | 88.4% | 82.8% |
| `s2_terminal_arch5` (150M) | `0.6.0` | `terminal_focus.json`, archive | 32.3% | 6.617 | 95.0% | 92.2% |
| **`s2_terminal_fresh` (150M)** | **`0.6.0`** | **`terminal_focus.json`, fresh starts** | **37.2%** | 6.571 | 94.1% | 91.1% |
| Zero-shot on Engine 0.7.0 (+0M) | `0.7.0` | same `s2_terminal_fresh` weights | **47.9%** | 7.012 | — | — |
| `v070_s2_g990_200M` (200M reference) | `0.7.0` | `terminal_focus`, **`γ=0.99`**, `LR=5e-5` | 52.3% `[49.3, 55.4]` | 7.182 | 97.1% | 95.2% |
| `v070_s2_g995_400M` (350M) | `0.7.0` | `terminal_focus`, **`γ=0.995`**, `LR=5e-5` | **63.6%** `[60.6, 66.5]` | 7.241 | 97.6% | 95.0% |
| **`v070_s3_polish_200M` (100M)** | **`0.7.0`** | **`terminal_focus`, `γ=0.997`, `LR=2e-5`** | **69.7%** `[66.8, 72.5]` | **7.373** | **98.2%** | **96.0%** |

**Comparison limits:** the 0.6 1B baseline was evaluated with stochastic actions, while the later Stage-2/0.7 values here use deterministic actions. The baseline and 0.6 Stage-2 records have 1,000 actual games; the 0.7 zero-shot and training evaluations have 1,024. Cross-engine scores also change `PLAY_BEST` semantics and should be read as historical progression.

The **37.2% vs 25.0%** comparison changes more than reward: `s2_terminal_fresh` uses fresh starts and **60** critic-warmup iterations, while `s2_default_arch5` uses Ante≥5 archive restarts and **30** warmup iterations. Even the archive-to-archive comparison (**32.3% vs 25.0%**) changes warmup length. See [Stage-2 configurations](../results/2026-12-13_stage2_v060.json).

At 200M steps, the **61.2% vs 52.3%** comparison is an observed **+8.9 percentage-point** difference, not an isolated estimate of the effect of `γ`. The `γ=0.995` run uses **80** warmup iterations and a planned **400M-step** run, versus **40** and **200M** for `γ=0.99`; the cosine entropy schedule depends on that total horizon. These comparisons motivate further matched experiments, rather than establishing a single cause.

## 3. Four evaluation seed streams (4,096 actual games)

The table evaluates the same `v070_s3_polish_200M/ckpt_100007936.pt` on four game-seed streams. Every deterministic stream contains **1,024 actual games**; the stochastic row is separate and is excluded from the combined total. Evaluation across several streams gives evidence about game-to-game variation, but cannot establish absence of memorization or replace independent training-seed replication.

| Evaluation seed | Policy mode | Wins / games | Win rate (Wilson 95% CI) | Mean Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|---:|
| `20261211` | deterministic | 714 / 1,024 | 69.7266% [66.8, 72.5] | 7.373 | 98.2% | 96.0% |
| `42` | deterministic | 698 / 1,024 | 68.1641% [65.2, 70.9] | 7.340 | 97.9% | 95.4% |
| `999999` | deterministic | 695 / 1,024 | 67.8711% [64.9, 70.7] | 7.402 | 98.2% | 96.6% |
| `7777777` | deterministic | 686 / 1,024 | 66.9922% [64.1, 69.8] | 7.422 | 98.4% | 96.8% |
| **Combined deterministic suite** | **deterministic** | **2,793 / 4,096** | **68.1884766% ≈ 68.19%** | **7.384** | **98.2%** | **96.2%** |
| `20261211` | stochastic (separate) | 669 / 1,024 | 65.3320% [62.4, 68.2] | 7.262 | 97.4% | 95.4% |

The combined rate is calculated from **2,793 / 4,096**, not from rounded row percentages. Numerical experiment records remain unchanged; older release figures or commits may retain the nominal “4,000 games” label.

## 4. Champion Behavior & Boss Hazard Analysis (1,024 Games)

![Boss Hazard Reduction](figures/boss_hazard_v070_champion.png)

![Hazard by Blind](figures/hazard_by_blind_v070_champion.png)

- **Observed survival and Showdown outcomes**: **0/1,024 (0.0%)** deaths on Ante 1 Small Blind; **809/1,024 (79.0%)** reach Ante 8 Showdown Boss and **714/809 (88.3%)** win.
- **Observed Boss death rates (0.6.0 1B → 0.7.0 policy; descriptive comparison)**:
  - **Violet Vessel**: 87.2% → **36.4%** (−50.8 percentage points)
  - **Crimson Heart**: 53.7% → **20.2%** (−33.5 percentage points)
  - **Amber Acorn**: 44.3% → **12.3%** (−32.0 percentage points)
  - **Verdant Leaf**: 43.2% → **3.5%** (−39.7 percentage points)
  - **The Needle**: 36.1% → **9.3%** · **The Wall**: 27.6% → **5.1%** · **The Mouth**: 25.3% → **7.8%** · **The Eye**: 19.7% → **4.3%** · **The Ox**: 18.2% → **4.2%**
- **Active shop hunting & xMult pivots**: Rerolls jumped to **15.02/game** (`7.59%` of all actions); buys **7.93 Jokers/game**, uses **7.59 consumables/game**, buys **2.63 vouchers/game**. Sells early tempo/econ Jokers (**Ice Cream** ×204, **Chaos the Clown** ×179, **Swashbuckler** ×174, **Golden Joker** ×137) to build xMult/scaling endgames: **Green Joker** (held in 290 wins), **Banner** (263), **Bull** (195), **Abstract Joker** (184), **Ramen** (177), **Bootstraps** (174), **Throwback** (171, paired with 4.46 skips/win), **Card Sharp** (155, paired with 45.6% Pair + **Mercury** ×1,409). Economy powered by **The Hermit** (×1,084), **Temperance** (×956), and vouchers **Grabber** (375), **Overstock** (310), **Director's Cut** (308).

## 5. Reproduction & Hugging Face Hub Artifacts

The release archive recorded 311 checksum entries at the time of 0.7 publication. Its checkpoints, `.safetensors` weights, logs, evaluations, diagnostics, and figures remain available at [`Soane/joker-guide-checkpoints`](https://huggingface.co/Soane/joker-guide-checkpoints); 311 is a historical manifest count, not the current repository-wide file count.

- **Champion weights**: `v070_stage2_stage3/v070_s3_polish_200M/model.safetensors` (`sha256: 2402a9191969cf624ee851866150f12cc8945cd8070f2881e077b25e757a8ae3`)
- **Champion full checkpoint**: `v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt`

Use a new checkout for this historical engine; the current `main` has a different action mask. The commands pin the v0.7.0 source commit and an immutable Hub revision containing the full checkpoint.

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v070
cd joker-guide-v070
git checkout --detach d51269e2724679002f55e075445c575963b57c71
python -m pip install -e ./python-env
python -m pip install maturin huggingface_hub safetensors
cd rust-engine/py
maturin build --release --out ../../dist/v070-wheels
cd ../..
python -m pip install --force-reinstall dist/v070-wheels/joker_core-*.whl

python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    "Soane/joker-guide-checkpoints",
    "v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt",
    revision="5336360fb26573343978084466a6daa59595b00b",
    local_dir="checkpoints",
)
PY

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v070_stage2_stage3/v070_s3_polish_200M/ckpt_100007936.pt \
  --episodes 1024 --n-envs 256 --deck red --stake white \
  --seed 20261211 --deterministic
```

The [archived 0.7 runner](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v070_stage2_stage3/run_v070.sh) uses `--episodes 1000 --n-envs 256 --seed 20261211 --deterministic` for checkpoint evaluation. The collector rounds this to four games per environment, giving **1,024 games**. The explicit 1,024-game command above has the same quota. The archived script does not include the later four-seed loop: the multi-seed result JSON records seeds and actual game counts, but does not separately record their environment count. Running the other seed labels with this example is an explicit evaluation configuration, not an additional provenance claim.

Omit `--deterministic` for stochastic evaluation and report that mode separately. Keep the engine, checkpoint hash, environment count, seed, device, and software versions in the result record.

### Optional: the recorded Stage-2 training configuration

This command runs the `γ=0.995`, 400M-step Stage-2 configuration; it is not the subsequent Stage-3 polishing run. Use an unused output directory, since the trainer automatically resumes from an existing `ckpt_latest.pt`. New training can produce different weights and outcomes.

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    "Soane/joker-guide-checkpoints",
    "v060_stage2/s2_terminal_fresh/ckpt_150011904.pt",
    revision="5336360fb26573343978084466a6daa59595b00b",
    local_dir="checkpoints",
)
PY

PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy --seed 0 \
  --init-weights checkpoints/v060_stage2/s2_terminal_fresh/ckpt_150011904.pt \
  --reward-config configs/reward/terminal_focus.json \
  --gamma 0.995 --learning-rate 5e-5 --ent-coef 0.02 --ent-final 0.008 --critic-warmup-iters 80 \
  --timesteps 400000000 --save-interval 50000000 --out runs/v070_s2_g995
```
