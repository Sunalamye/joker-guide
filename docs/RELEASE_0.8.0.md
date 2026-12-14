# Engine 0.8.0: 69.68% across 4,096 evaluation games, from-scratch learning, and Endless Mode

[繁體中文版本](RELEASE_0.8.0.zh-TW.md)

**Published release: [v0.8.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.8.0), source commit `fa48095d05613895c806024e1353cf203fb4e7de`.** Engine 0.9 remains ongoing work on `exp/engine-09`; it is not part of these released results. Release validation reported **414/414 Rust tests** and **15/15 Python tests** passing.

This page reports simulator results from the [original evaluation records](../results/2026-12-14_v080_release.json) and [Endless records](../results/2026-12-14_endless_v080.json). There has not yet been a live-game replay validation. The numerical JSON records remain unchanged; their evaluation-summary descriptions have been corrected. The actual `episodes`, `win_rate`, and per-checkpoint metrics determine the tables below. Older commits and archived figures may retain release-time annotations.

## 1. Results and their scope

- **Published White Stake policy:** `v080_boss_arch6_200M` won **2,854 of 4,096 games (69.677734375%, rounded to 69.68%)** across four deterministic evaluation seed streams. Its best individual stream was **70.1%**; a separate stochastic evaluation was **67.0%**.
- **From random initialization:** `v080_scratch_macro_100M` reached **20.5%** at 25M steps, **41.0%** at 50M, and **47.9%** at 100M. The recorded full-run `wall_seconds` is **747 (12 min 27 s)**. The original “about 10 min” description is a training-throughput approximation; it is not the full run's measured wall time.
- **Endless Mode without Endless-specific training:** across **1,024 games**, the published policy reached median Ante **10**, maximum Ante **11**, and a highest single hand of **4,427,691 chips**. These results do not establish completion of higher Endless antes.
- **Training throughput:** `v080_champ_s4_300M` reported **272,325 steps/s** at the end of training; `v080_boss_arch6_200M` reported **262,170 steps/s**. These are different runs.

The earlier **“40×”** claim compares 25M steps in the 0.8 macro-action system (20.5%) with 1B steps in the 0.6 baseline (19.7%). Engine behavior, action granularity, rewards, and training settings changed together. This is a cross-system comparison, not a controlled estimate of a 40× algorithmic improvement, and environment-step counts do not represent identical low-level decisions across these systems.

[Original from-scratch plot](figures/v080_speedrun_vs_1B.png) · [Original Endless plot](figures/v080_endless_mode.png). These archived figures retain their release-time annotations; use the corrected counts and timing on this page.

## 2. Engine changes and run-level evaluations

Engine 0.8.0 added pruning to `smart_play_best_mask`, a constant-time `PLAY_BEST` legality check, and `DISCARD_BEST` (action type **18**; **19 action types**, **78 mask entries**, **23 action heads**). The discard heuristic protects selected held-card effects and hand structures while respecting forced selection. It also added cosine learning-rate scheduling, 0.6/0.7 → 0.8 action-head expansion, and `BatchEnv(endless=True)` with `scripts/eval_endless.py`.

The recorded deterministic batches below use **1,024 games** each. The published JG-Eval v1 default is 1,000 games with 100 environments. The [archived v0.8 runner](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v080_release/run_v080.sh) instead requested 1,000 games across **256 environments**; the collector rounds up to four games per environment, or **1,024 actual games**. Keep this environment count when reproducing these seed streams, and report the actual sample size. The Gold run is explicitly labeled in the stake column.

| Run | Stake | Initialization / key settings | Final training throughput | Best recorded checkpoint | Wins / games | Win rate (Wilson 95% CI) | Mean Ante at that checkpoint |
|---|---|---|---:|---|---:|---:|---:|
| `v080_scratch_macro_100M` | White | Random weights; macro-only, `γ=0.995`, cosine LR, PPG=2 | 168.9k steps/s | `ckpt_100007936.pt` | 491 / 1,024 | **47.9%** [44.9, 51.0] | **6.869** |
| `v080_champ_s4_300M` | White | 0.7 policy transfer; `γ=0.997`, LR `3e-5→5e-6` | 272.3k steps/s | `ckpt_250019840.pt` | 707 / 1,024 | **69.0%** [66.1, 71.8] | **7.262** |
| `v080_boss_arch6_200M` | White | Ante≥6 Boss archive, restart `p=0.3`; `γ=0.997`, LR `1.5e-5→3e-6` | 262.2k steps/s | `ckpt_200015872.pt` | 711 / 1,024 | **69.4%** [66.5, 72.2] | **7.314** |
| `v080_gold_stake_200M` | Gold | White policy transfer; full action heads, `terminal_focus` | 264.1k steps/s | `ckpt_200015872.pt` | 1 / 1,024 | **0.098%** [0.017, 0.551] | **3.468** |

Each row's outcome metrics refer to the named checkpoint; throughput is the run's reported final value. The Gold run's final evaluation had mean length **909.61**, Ante≥2 **92.2%**, and Ante≥3 **78.6%**. Sparse positive terminal feedback and SELECT loops were identified as possible contributors in the experiment notes; a macro-only curriculum is a proposed follow-up, not an established fix from this release.

## 3. Four evaluation seed streams, one trained checkpoint

All rows below evaluate `v080_boss_arch6_200M/ckpt_200015872.pt`. They measure variation across game streams, **not variation across independent training runs**. The run metadata records training `seed=0`; the four evaluation streams do not satisfy the protocol's recommendation to train at least three seeds when comparing learning methods.

| Evaluation seed | Policy mode | Wins / games | Win rate | Mean Ante | Ante≥2 | Ante≥3 |
|---|---|---:|---:|---:|---:|---:|
| `20261211` | deterministic | 711 / 1,024 | 69.4336% | 7.314 | 97.2% | 95.0% |
| `42` | deterministic | 711 / 1,024 | 69.4336% | 7.377 | 97.0% | 95.0% |
| `999999` | deterministic | 714 / 1,024 | 69.7266% | 7.393 | 98.3% | 96.5% |
| `7777777` | deterministic | 718 / 1,024 | 70.1172% | 7.307 | 97.0% | 94.5% |
| **Combined deterministic suite** | **deterministic** | **2,854 / 4,096** | **69.6777% ≈ 69.68%** | **7.348** | **97.4%** | **95.3%** |
| `20261211`, separate evaluation | stochastic | 686 / 1,024 | 66.9922% | 7.382 | 97.5% | 96.2% |

**Count correction:** the original “4,000 / 69.65%” label used nominal game counts and averaged already-rounded percentages. The records contain 4 × 1,024 games; pooling their exact wins gives 2,854 / 4,096. The stochastic row is separate and is not included in this total. Multiple evaluation streams are useful evidence, but do not prove the absence of overfitting or establish an across-training-seed improvement.

## 4. Endless Mode evaluation (1,024 games per model)

Both models were evaluated on Red Deck / White Stake with `seed=20261211`, deterministic actions, and no Endless-specific training.

| Model | Mean Ante | Median Ante | Max Ante | Ante 9+ | Ante 10+ | Ante 11+ | Highest single-hand score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v080_boss_arch6_200M` | 8.649 | 10.0 | 11 | 68.2% | 53.4% | 89 / 1,024 (8.7%) | **4,427,691** |
| `v080_scratch_macro_100M` | 7.585 | 8.0 | 11 | 46.9% | 27.6% | 17 / 1,024 (1.7%) | **1,170,058** |

For the published policy, the episode containing the highest single hand scored **28,304,433 chips in total**. No recorded episode reached Ante 12. These are observed finite-sample results, not maximum-performance guarantees.

## 5. Load the published policy and reproduce evaluation

Artifacts are under [`Soane/joker-guide-checkpoints/v080_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v080_release). Use a new checkout and the pinned source and Hub revisions below. `eval_compare.py` expects the full `.pt` checkpoint, including architecture and action settings; the `.safetensors` file contains weights only.

| Artifact | Hub path | SHA-256 |
|---|---|---|
| Published policy full checkpoint | `v080_release/v080_boss_arch6_200M/ckpt_200015872.pt` | `84b33630710c9ebc6ecf7e648e12722dd6bf8d6a9474cafc0e779b52bed8f333` |
| Published policy weights | `v080_release/v080_boss_arch6_200M/model.safetensors` | `ad5193b58049409cd6fa4a1515e4bd215e83085e5178a98854f59b039f699799` |
| From-scratch weights | `v080_release/v080_scratch_macro_100M/model.safetensors` | `a4e0673ca4ce2ca91dd9621983556744640af497894946526161a4895c7fd4bb` |

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v080
cd joker-guide-v080
git checkout --detach fa48095d05613895c806024e1353cf203fb4e7de
python -m pip install maturin huggingface_hub safetensors
python -m pip install -e ./python-env
cd rust-engine/py
maturin build --release --out ../../dist/wheels
cd ../..
python -m pip install --force-reinstall dist/wheels/joker_core-*.whl

python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="Soane/joker-guide-checkpoints",
    filename="v080_release/v080_boss_arch6_200M/ckpt_200015872.pt",
    revision="5336360fb26573343978084466a6daa59595b00b",
    local_dir="checkpoints",
)
PY

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v080_release/v080_boss_arch6_200M/ckpt_200015872.pt \
  --deck red --stake white --episodes 1024 --n-envs 256 \
  --seed 20261211 --deterministic
```

**Evaluation setup:** the [archived runner](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v080_release/run_v080.sh) used `--episodes 1000 --n-envs 256`, including the four-seed suite. The collector assigns `ceil(1000 / 256) = 4` games to each environment, producing **1,024 actual games**. The explicit `--episodes 1024 --n-envs 256` command above uses the same four-game quota per environment.

Repeat the last command with seeds `42`, `999999`, and `7777777` to use the four published seed labels. Omit `--deterministic` for stochastic evaluation, and report it separately. Record the source revision, checkpoint hash, environment count, actual games, seed, and policy mode with each result.

The Endless evaluation of the same downloaded checkpoint is:

```bash
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast checkpoints/v080_release/v080_boss_arch6_200M/ckpt_200015872.pt \
  --deck red --stake white --episodes 1024 --n-envs 256 \
  --seed 20261211 --deterministic
```

## 6. Train the 100M from-scratch configuration

After the pinned setup above, this reproduces the released training configuration on a CUDA GPU. It does not promise identical weights or scores from a new run. Start with an unused output directory: the trainer resumes automatically if `ckpt_latest.pt` already exists there.

```bash
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 2048 --n-steps 16 --n-epochs 3 --batch-size 4096 --net-arch 256 256 --activation silu \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy --seed 0 \
  --disable-action-types 0 1 2 --relevant-heads --reward-config configs/reward/terminal_focus.json \
  --gamma 0.995 --learning-rate 5e-4 --lr-schedule cosine --lr-final 3e-5 --ent-coef 0.04 --ent-final 0.005 \
  --ppg-aux-epochs 2 --timesteps 100000000 --save-interval 25000000 --out runs/v080_scratch_100M
```

The recorded run used 100,007,936 actual steps, final throughput 168,881 steps/s, and 747 seconds of wall time. Hardware, compilation, evaluation overhead, and random initialization affect a new run's duration and outcome. Published measurements and original logs remain the reference for this release.
