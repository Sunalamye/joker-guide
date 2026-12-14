# Historical Engine 0.6.0 Release & Reproduction Guide

[繁體中文](RELEASE_0.6.0.zh-TW.md) · [README](../README.md) · [Behavior Report](BEHAVIOR_V060_1B.md) · [Research Log](RESEARCH_LOG.md)

**Historical release.** See **[Engine 0.8.0](RELEASE_0.8.0.md)** for the 0.8 GitHub release. This page preserves the 0.6 models, actual 1,000-game evaluations, and version-specific instructions; its 77-entry action mask should not be substituted for 0.8's 78 entries.

Engine 0.6.0 ([PR #48](https://github.com/Sunalamye/joker-guide/pull/48)) was merged into `main` at `44afc2db947e86861e979d3d0714a3bf5259768b`. The two 1B-step training runs used PR #48 checkout `687f4976e334a84903ba15accb86bf2dbcdb8907` on Colab L4 (subsequent commits before merge were docs, result records, and recovery scripts; CI passed on PR head `fe4b1e7fb7ad068b8b33d32888ba63a1e51d08dc`).

---

## 1. What Changed in Engine 0.6.0

Game rules are unchanged from 0.5.0; observation and action spaces changed, so 0.4/0.5 checkpoints cannot be loaded on 0.6.0:

- **Action 17 `PLAY_BEST` (macro):** selects the scoring cards of the best poker hand among visible hand cards and plays them in one step (action mask `76 → 77`; info reports `PLAY`).
- **Observation `power` (4 dims):** best single-hand score of the current or previous blind relative to the next blind and boss targets (fixed in PR #48 so post-boss shops compare against the next ante's Small Blind rather than the cleared boss).
- **Observation `jokerN.value` (4 dims per joker):** accumulated chips / mult / x_mult / counter of scaling jokers (e.g., Green Joker, Ride the Bus, Spare Trousers, Bull, Bootstraps).
- **Observation width:** full `4,307 → 4,343` dims; compact `576 → 608` dims (`605` used).
- **Reward options (off by default; bit-identical when disabled):**
  - `configs/reward/shop_fix.json`: fixes xMult joker purchase bonus (wiring `EnvInfo.joker_bought_id` and correcting two joker IDs), removes full-row sell penalty from Ante 3 onward, and removes base/saturation reroll penalties above $25.
  - `configs/reward/pbrs.json`: terminal reward + potential-based shaping only (`potential`, `potential_gamma`).
  - `configs/reward/minimal.json`: sparse terminal/blind-clear reward only.
- **Trainer additions (`joker_env.fast_ppo`):** `--activation silu|relu|tanh`, flexible `--net-arch` (e.g. `256 256`, `128 128`), `--deep-sets` slot encoder, Go-Explore / archive restarts (`--start-mode archive`, `--archive-restart-p`, `--archive-min-ante`, `--archive-by-level`), Self-Imitation Learning (`--sil-coef`), CEM, PPG, HL-Gauss, PopArt, Huber/symlog value heads, and `--disable-action-types`.

---

## 2. Best Recorded Runs (1B Steps)

Both 1B-step runs were trained on one Colab L4 (Red Deck / White Stake, training seed 0, default reward, 2,048 envs, batch 4,096). Recorded evaluations contain **1,000 actual games** each. The [published 2×256 model metadata](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v060_silu_2x256_1B/config.json) distinguishes training `seed=0` from evaluation `seed=20261211`; the reported evaluation uses stochastic actions.

| Setting | `v060_silu_2x256_1B` (best recorded 0.6 1B run) | `v060_silu_1B` |
|---|---|---|
| Engine | 0.6.0 (`687f4976`) | 0.6.0 (`687f4976`) |
| Network | **SiLU, 256 × 2** (1,079,001 params) | SiLU, 256 × 3 |
| Training | 1,000,013,824 steps, seed 0, Colab L4 | 1,000,013,824 steps, seed 0, Colab L4 |
| Wall time / Speed | 3,706 s (~62 min); 274,482 env-steps/s | 3,889 s (~65 min) |
| **Win rate (1B)** | **197/1,000 (19.7%, CI 17.35–22.28%)** | **163/1,000 (16.3%, CI 14.14–18.72%)** |
| **Mean ante (1B)** | **6.069** | **5.720** |
| Ante ≥ 2 / ≥ 3 | **94.0% / 89.6%** | 91.0% / 85.5% |
| Final checkpoint SHA-256 | `79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed` | `32080bb12c618d7241912c06b...` (see recovery JSON) |
| Data file | [2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json) | [2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json) |

### 1B learning curves (JG-Eval v1, 1,000 games)

| Steps | `v060_silu_2x256_1B` Mean Ante | Win Rate | `v060_silu_1B` Mean Ante | Win Rate |
|---:|---:|---:|---:|---:|
| 100M | 4.634 | 3.9% | 4.583 | 3.7% |
| 200M | 5.111 | 7.5% | 4.817 | 6.4% |
| 300M | 5.335 | 9.9% | 5.160 | 8.8% |
| 400M | 5.570 | 14.5% | 5.200 | 9.7% |
| 500M | 5.641 | 11.7% | 5.267 | 8.6% |
| 600M | 5.832 | 15.2% | 5.510 | 11.4% |
| 700M | 6.080 | 19.0% | 5.549 | 13.7% |
| 800M | 5.994 | 17.2% | 5.618 | 12.5% |
| 900M | 6.072 | 19.8% | 5.671 | 15.9% |
| **1,000M** | **6.069** | **19.7%** | **5.720** | **16.3%** |

![Recorded engine 0.6 learning curve](figures/progress_v060_1B.svg)

![Cross-engine progression 0.3.1 to 0.6.0](figures/progress_all_engines.png)

*Cross-engine curves are descriptive rather than a controlled single-variable ablation because observations, actions, and network architectures change across releases.*

---

## 3. Reproduction Guide

### 3.1 Build Engine 0.6.0 and Install Python Environment

Requires Python 3.10+, PyTorch, and a Rust toolchain (`rustup`).

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v060
cd joker-guide-v060
git checkout --detach 7aeea12baa3c324697cc5e292ab093638aeed146
# Pinned v0.6.0 release; current main is a newer engine.
pip install -e ./python-env
pip install maturin huggingface_hub safetensors
(cd rust-engine/py && maturin build --release -o /tmp/jg060-wheels)
pip install /tmp/jg060-wheels/joker_core-*.whl
```

Quick engine check:

```bash
python -c "import joker_core; print(joker_core.ENGINE_VERSION)"
# expected: 0.6.0
```

### 3.2 Load the Historical 0.6 Inference Policy (Safetensors)

The single-file `safetensors` weights (`v060_silu_2x256_1B/model.safetensors`, SHA-256 `7309d8850da3db59fb9e6367c11aa9f6d24fb142013b0261db02430d17b983d2`) are published directly on [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints). No pickle is loaded for inference:

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from joker_env.fast_ppo import ActorCritic

weights = hf_hub_download(
    "Soane/joker-guide-checkpoints", "v060_silu_2x256_1B/model.safetensors",
    revision="5336360fb26573343978084466a6daa59595b00b",
)
model = ActorCritic.from_checkpoint_args(
    {"net_arch": [256, 256], "activation": "silu", "shared_trunk": False},
    compact=True,
)
model.load_state_dict(load_file(weights), strict=True)
model.eval()
# dist, value = model(obs, mask)  # obs: (N, 608) compact, mask: (N, 77) bool
```

*(The sharded fragment recovery script `python scripts/recover_v060_policy.py --output v060.safetensors` also remains available under `recovery/v060_silu_2x256_1B/`.)*

*The Hub root weights are legacy 0.4 assets. `latest_policy` is a metadata pointer that can advance to newer releases and is not a fixed selector for 0.6. To load this historical model, use the explicit `v060_silu_2x256_1B/` path and pinned revision shown above.*

### 3.3 Download the Full Checkpoint & Reproduce JG-Eval v1

To run `eval_compare.py`, `behavior_report.py`, `diagnose_losses.py`, or resume training with optimizer state, download the `.pt` checkpoint directly from the Hub and verify its SHA-256 against `SHA256SUMS` before loading the PyTorch pickle:

```bash
JG060_CKPT=$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("Soane/joker-guide-checkpoints", "v060_silu_2x256_1B/ckpt_1000013824.pt", revision="5336360fb26573343978084466a6daa59595b00b"))')
sha256sum "$JG060_CKPT"
# expected: 79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed

# Reproduce JG-Eval v1 (1,000 games, Red Deck / White Stake, seed 20261211)
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast "$JG060_CKPT" --episodes 1000 --n-envs 100 --deck red --stake white --seed 20261211
```

*Stochastic action sampling and floating-point computation can differ across devices and software versions despite using the same seed. The Wilson interval describes uncertainty in the estimated win probability for the recorded evaluation; it is not a prediction interval or a guarantee that another CPU/GPU run will fall inside 17.35–22.28%. Record the device, software, policy mode, and actual game count for each run.*

### 3.4 Reproduce Behavior & Boss-Hazard Diagnostics

```bash
# Behavior statistics + first recorded win report
PYTHONPATH=python-env/src python scripts/behavior_report.py \
  "$JG060_CKPT" --episodes 1000 --deck red --stake white --seed 20261211 \
  --out /tmp/behavior_v060.json --story-out /tmp/behavior_win.md

# Blind-by-blind and per-boss mortality diagnostics
PYTHONPATH=python-env/src python scripts/diagnose_losses.py \
  "$JG060_CKPT" --episodes 1000 --deck red --stake white --seed 20261211 \
  --out /tmp/hazard_v060.json
```

### 3.5 Reproduce Training From Scratch

**Best recorded 0.6 1B policy (`v060_silu_2x256_1B`, ~62 min in the recorded Colab L4 run):**

```bash
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 1000000000 --save-interval 100000000
```

**Fast 100M-step experiments (~7 min on L4, ~11–16 min on T4):**

```bash
# 2-layer 256 + SiLU (5.13 mean ante, 7.9% win rate at 100M)
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 100000000 --save-interval 25000000

# Highest 100M mean ante: Deep Sets + SiLU + 2-layer 256 (5.25 mean ante, 7.9% win rate)
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --deep-sets --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 100000000 --save-interval 25000000

# Sparse reward with Ante>=4 archive restarts (recorded 4.58 / 4.64 across 2 seeds)
PYTHONPATH=python-env/src python -m joker_env.fast_ppo \
  --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 \
  --reward-config configs/reward/minimal.json \
  --start-mode archive --archive-restart-p 0.3 --archive-min-ante 4 \
  --net-arch 256 256 256 \
  --cuda-graph --amp --compile-update --compile-policy \
  --double-buffer --compact-obs --zero-copy \
  --seed 0 --timesteps 100000000 --save-interval 25000000
```

To continue from the downloaded 1B checkpoint, pass `--resume "$JG060_CKPT"`. Use a separate unused `--out` directory for each new experiment; the trainer otherwise resumes an existing `ckpt_latest.pt` automatically.

---

## 4. All 20 Engine 0.6.0 Screening & 1B Runs

Full structured data: [results/2026-12-13_v060_100M.json](../results/2026-12-13_v060_100M.json), [results/2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json), [results/2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json), and [results/2026-12-13_colab_recovery.json](../results/2026-12-13_colab_recovery.json). All failed and weak runs are retained.

![Engine 0.6.0 100M screening results](figures/v060_100M_mean_ante.png)

### 100M-step screening runs (18 runs, 17 configs)

| Configuration | GPU | Wall | Mean ante | Win rate | Ante ≥ 2 | Key flags |
|---|---|---:|---:|---:|---:|---|
| `v060_ds_silu_net2x256` | T4 | 939s | **5.249** | **7.9%** | 90.5% | `--deep-sets --activation silu --net-arch 256 256` |
| `v060_fix_deepsets` | T4 | 1,015s | 5.201 | 6.8% | 90.3% | `shop_fix` + `--deep-sets --net-arch 256 256 256` |
| `v060_deepsets` | T4 | 889s | 5.169 | 7.7% | 90.5% | `--deep-sets --net-arch 256 256 256` |
| `v060_silu_net2x256` | T4 | 674s | 5.130 | **7.9%** | 90.5% | `--activation silu --net-arch 256 256` |
| `v060_silu` | L4 | 469s | 5.000 | 4.7% | 91.4% | `--activation silu --net-arch 256 256 256` |
| `v060_net2x256` | L4 | 430s | 4.911 | 5.0% | 89.7% | `--net-arch 256 256` |
| `v060_net2x128` | L4 | 420s | 4.877 | 4.1% | 88.5% | `--net-arch 128 128` |
| `v060_nomacro` | T4 | 715s | 4.669 | 2.3% | 89.2% | `--disable-action-types 17 --net-arch 256 256 256` |
| `v060_minimal_arch30_s1` | T4 | 666s | 4.644 | 4.5% | 85.8% | `minimal` + archive (`p=0.3`, ante ≥ 4), seed 1 |
| `v060_minimal_arch30` | T4 | 666s | 4.580 | 2.9% | 85.8% | `minimal` + archive (`p=0.3`, ante ≥ 4), seed 0 |
| `v060_base` *(reference)* | L4 | 506s | 4.568 | 3.9% | 86.3% | `--net-arch 256 256 256` (tanh, default reward) |
| `v060_fix` | L4 | 400s | 4.489 | 3.0% | 86.1% | `shop_fix` |
| `v060_fix_levels30` | T4 | 665s | 4.462 | 3.1% | 85.0% | `shop_fix` + `--archive-by-level` (`p=0.3`, ante ≥ 4) |
| `v060_fix_arch30` | L4 | 413s | 4.324 | 2.1% | 84.5% | `shop_fix` + archive (`p=0.3`, ante ≥ 4) |
| `v060_fix_sil` | T4 | 706s | 4.195 | 3.6% | 83.1% | `shop_fix` + `--sil-coef 0.1` |
| `v060_fix_arch30_sil` | L4 | 473s | 4.017 | 2.8% | 83.1% | `shop_fix` + archive + `--sil-coef 0.1` |
| `v060_pbrs_arch30` | T4 | 671s | 3.205 | 0.6% | 73.0% | `pbrs` + archive (`p=0.3`, ante ≥ 4) |
| `v060_pbrs` | L4 | 382s | 1.380 | 0.0% | 29.5% | `pbrs` only |

### Key Takeaways from Screening

1. **Promising settings in this screening:** smaller networks, SiLU, and Deep Sets produced some of the better recorded outcomes. At 100M steps, `silu_net2x256` scored 5.13 mean Ante / 7.9% wins and `ds_silu_net2x256` scored 5.25 / 7.9%. The older 0.4 1B result was 5.01 / 5.8%; comparing them also changes engine features and action space, so this does not isolate architecture or establish a general ranking of methods.
2. **Sparse reward with archive restarts warrants further study:** the older 0.4 `minimal` run recorded 1.05 mean Ante / 0% wins, whereas 0.6 archive restarts from Ante≥4 (`p=0.3`) recorded **4.58 / 2.9%** (training seed 0) and **4.64 / 4.5%** (seed 1). Engine version, observations, macro actions, and reset distribution differ. These two runs support testing late-state exposure, but do not establish that exposure is the sole cause or that sparse rewards are generally sufficient.
3. **The tested PBRS configurations performed poorly:** `v060_pbrs` recorded 1.38 mean Ante / 0% wins and `v060_pbrs_arch30` recorded 3.21 / 0.6%. This is a result for these potentials and finite training budgets, not a general failure of potential-based reward shaping.
4. **The tested SIL setting underperformed:** with `--sil-coef 0.1`, mean Ante was lower in these comparisons (`4.49 → 4.20` and `4.32 → 4.02` with archive restarts). This does not establish that all data reuse harms PPO.
5. **Provenance and uncertainty:** L4 runs used `687f4976e334a84903ba15accb86bf2dbcdb8907`; T4 runs used `cc776b91e0d0f9b47dbfcb425337e1660a4a3dcc`. Most configurations have one training seed. Evaluation confidence intervals quantify sampling uncertainty for a fixed policy; they do not estimate variation across independent training runs.

---

## 5. Publication Status & Limits

- **Historical GitHub release:** [v0.6.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.6.0) exists at `7aeea12baa3c324697cc5e292ab093638aeed146`. The [v0.8.0 GitHub release](RELEASE_0.8.0.md) has separate loading instructions; current `main` should not be used as an implicit 0.6 version pin.
- **Historical Hugging Face archive:** the 0.6 release audit recorded **214 checksum entries** on [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints). This is the release-time manifest count, not the current repository-wide file count. The archived assets include:
  - `v060_silu_2x256_1B/`: single-file `model.safetensors` + all 10 checkpoints (100M–1B) + `config.json`
  - `v060_silu_1B/`: single-file `model.safetensors` + all 10 checkpoints (100M–1B)
  - `screening_v060/`: all 18 100M screening checkpoints (`v060_base` through `v060_ds_silu_net2x256`)
  - `logs/`: `v060_silu_2x256_1B_logs.tgz`, `v060_silu_1B_logs.tgz`, `v060_L4_logs.tgz`, `v060_T4_logs.tgz`, `tb_L4.tgz`
  - `behavior/`: `BEHAVIOR_V060_1B.md`, `behavior_v060_1B.json`, `hazard_v060_1B.json`
- **Scientific limits:** Simulator-only evaluation (no live Balatro client validation); single training seed for both 1B runs; cross-engine comparisons are descriptive, not controlled ablations.
