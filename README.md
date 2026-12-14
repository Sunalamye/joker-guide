# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[繁體中文版本](README.zh-TW.md)

> **Unofficial fan project.** Not affiliated with or endorsed by LocalThunk or Playstack. Balatro is their game; this repository re-implements its rules for research and contains no game code or assets. Please buy the game.

**A fast, rule-audited reinforcement-learning base for Balatro.** The game's rules run in Rust; PPO trains against the engine through PyO3. The published Engine 0.8.0 runs reached **272k steps per second** on a Colab L4. Checkpoints, `safetensors` weights, logs, evaluations, and archive checksums are available on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints).

**Published release: [v0.10.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.10.0).** Engine 0.10 adds zero-allocation action-mask/info fast paths, optional `--auto-forced` single-choice auto-advance, legal Balatro 1.0.1o Grandmaster micro rules (`Brainstorm` slot-0 + dual chaining, phase switching, pre-play hand ordering, `DNA`/`RideTheBus`/`Obelisk` guards), a 40-bucket AMS frontier archive, a PPG-detached 8-Ante survival hazard head (`--hazard-coef`), clamped dynamic FP16 loss scaling + a hard `torch.isfinite` save gate, and exact per-seed CRN evaluation (`--save-per-ep`, `--compare-to`). All 124 files (330 MB, 34/34 LFS SHA-256 verified; 563 Hub files total) are published under `v0100_release/` on Hugging Face. All reported scores are simulator results; live-game replay validation has not been completed.

**0.11 development:** the [candidate branch](https://github.com/Sunalamye/joker-guide/tree/feat/engine-011) adds training-boundary fixes, explicit native events, opt-in Entity/auxiliary experiments, and reproducibility tools. See the [engineering validation report](docs/ENGINE_0.11_VALIDATION.md), [implementation status and commands](docs/ENGINE_0.11_STATUS.md), and [roadmap](docs/ENGINE_0.11_ROADMAP.zh-TW.md) (繁體中文) for the complete CPU/Rust suites, real T4 gates, 110 verified production mutants, and measured update costs. Multi-seed training and new holdout gates remain pending. The published release remains **0.10.0**; this development work does not replace the published policy recommendations.

![Engine 0.10.0 Hero](docs/figures/progress_v0100_hero.svg)

## Engine 0.10.0: published policies, ablations and evaluation scope

| Published checkpoint (`v0100_release/`) | Evaluation | Recorded result |
|---|---|---|
| `v010_white_red_mse_100M` (Red/White, MSE, `--auto-forced`) | Five exact-CRN deterministic streams, 1,000 games each | **3,427 / 5,000 wins = 68.54%**; peak stream **704 / 1,000 (70.40%)** on `9999999`; mean len **145.3** (-13.6%); CRN vs 0.9.0 (`1000001`): `+1.40 pp` (`p=0.5049`) |
| `v010_white_red_clean_100M` (Red/White, HL-Gauss + frozen Hazard `0.15`) | Five exact-CRN deterministic streams, 1,000 games each | **3,248 / 5,000 wins = 64.96%**; mean len **135.9** (-19.2%) — continuous MSE beats 51-bin HL-Gauss by **+3.58 pp** on Welford-bounded `terminal_focus` rewards |
| Plasma 5-stage curriculum (`HL-Gauss + Hazard 0.15`, 100% NaN-free) | Exact-CRN `1000001` (1,000 games/stage; Stage 5 five streams = 5,000 games) | Black **14.20%** (142/1,000) → Blue **15.00%** (150/1,000) → Purple **4.00%** (40/1,000) → Gold AMS **0.70%** (7/1,000) → Gold Terminal **35 / 5,000 = 0.70%** (mean Ante **4.74**) |
| Endless 40-bucket AMS (`HL-Gauss`, `1000001`, 1,024 games each) | Deterministic Endless (`--auto-forced`) | Red @150M: **6 / 1,024 (0.59%) reach Ante ≥ 12** (`max_hand 9,378,281`); Plasma @50M: **95 / 1,024 (9.28%) Ante ≥ 11**, **`5,499,025` max hand**; Plasma @100M: **`592,208` P95** |
| Architecture audit (`DeepSets 512` vs `Entity Self-Attention` 2L Pre-LN) | Exact-CRN `1000001` (1,000 games each) | `DeepSets 512` (1.80M params): Blue `4.70%` → Gold **`0.00%`** (`p=0.0625`); `Entity Self-Attention` (0.81M params, Red/White **5M scratch probe**): **`mean_ante 4.78`**, **`97.5%` Ante ≥ 2**, **`0.30%` win** (~4× early sample efficiency vs MLP at ~11× step cost) |

The five evaluation seeds are `1000001`, `20260707`, `7777777`, `9999999` and `20261211`. Multi-stream rows evaluate one trained checkpoint across five streams, not five independent training runs. Core 0.10.0 `cargo-mutants 27.1.0` diff audit (`action_mask.rs`, `info.rs`, `step.rs`): **53/53 core viable mutants killed (100.0%, 0 missed: 52 caught + 1 timeout)** with **437/437** Rust tests and **50/50** Python tests green.

**[Engine 0.10 release, ablation & architecture audit guide](docs/RELEASE_0.10.0.md)** ([繁體中文](docs/RELEASE_0.10.0.zh-TW.md)) · [Standard-mode & curriculum records](results/2026-12-14_v0100_release.json) · [Endless records](results/2026-12-14_endless_v0100.json) · [0.10.0 Ablations & Architecture chart](docs/figures/v0100_ablation_and_arch.png) · [Cross-engine progression (0.3.1 → 0.10.0)](docs/figures/progress_all_engines.png)

## Engine 0.9.0: published policies and evaluation scope

| Published checkpoint | Evaluation | Recorded result |
|---|---|---|
| White Smart-Tarot, 150M | Five deterministic streams, 1,000 games each | **3,438 / 5,000 wins = 68.76%** |
| Red Gold transfer, 200M | Five deterministic streams, 1,000 games each | **41 / 5,000 = 0.82%**; mean Ante **4.4528** |
| Plasma Gold transfer, 100M | Five deterministic streams, 1,000 games each | **43 / 5,000 = 0.86%**; mean Ante **4.8396** |
| Red Gold from scratch, 150M | Four deterministic streams, 1,000 games each | **4 / 4,000 = 0.10%** |

The five evaluation seeds are `1000001`, `20260707`, `7777777`, `9999999` and `20261211`; the scratch evaluation lacks the fifth stream. Each row evaluates one trained checkpoint, not five independent training runs. White's **70.2% deterministic / 68.8% stochastic** results belong to `1000001`; the standard benchmark seed `20261211` records **68.6% / 66.1%**, respectively. Those separate stochastic runs are excluded from the 5,000-game deterministic total.

For Endless Mode, each recorded evaluation contains **1,024 games**. Red **100M** achieved the highest recorded single-hand score, **14,889,985**; Red **250M** achieved **209/1,024 reaching Ante ≥ 11 (20.4102%)**, with a different highest hand of **8,516,123**. Both reached Ante 12. Plasma **250M** reached Ante 12, while the published **300M** checkpoint reached at most Ante 11; Plasma's **5,026,564** highest hand belongs to **50M**. Reaching Ante 12 does not mean clearing it.

The 0.8 and 0.9 results use different engine behavior, checkpoint histories and evaluation streams. They do not isolate a Smart-Tarot or transfer-learning effect, and 0.9's five-stream mean is not evidence of an improvement over 0.8's four-stream mean. The mutation report separates caught mutants, timeouts and unresolved survivor classifications; it does not establish complete engine correctness.

**[Engine 0.9 release and reproduction guide](docs/RELEASE_0.9.0.md)** ([繁體中文](docs/RELEASE_0.9.0.zh-TW.md)) · [Standard-mode records](results/2026-12-14_v090_release.json) · [Endless records](results/2026-12-14_endless_v090.json) · [Mutation scope and outcomes](docs/MUTATION_TESTING.md)

The [corrected 0.9 overview](docs/figures/progress_v090_hero_corrected.svg) summarizes the archived measurements with the checkpoint and mutation-scope qualifications above. The [original 0.9 hero](docs/figures/progress_v090_hero.svg), [Endless chart](docs/figures/v090_endless_red_vs_plasma.png) and [Gold chart](docs/figures/v090_gold_stake_comparison.png) are archived release assets. Their four-stream, multiplier, checkpoint-combination and memorization captions are superseded by the corrected tables and limitations here.

### Historical Engine 0.8 release summary

| Published policy | From-scratch result | Validation reported for v0.8.0 | Evidence |
|---|---|---|---|
| **2,854 / 4,096 wins = 69.68%** across four evaluation seed streams; best stream **70.1%**, separate stochastic evaluation **67.0%** | **47.9%** after 100M steps; recorded wall time **747 s (12 min 27 s)** | 393 rules audited against 1.0.1o; 150 Jokers implemented; 414 Rust and 15 Python tests passed at release | [Raw evaluations](results/2026-12-14_v080_release.json), [evaluation protocol](docs/EVALUATION.md), [research log](docs/RESEARCH_LOG.md) |

The four streams evaluate **one trained checkpoint**; they are not four independently trained seeds. The original release's “4,000 games / 69.65%” label rounded the individual percentages before averaging. The raw records contain **1,024 games per stream**; the combined win rate is **69.677734375%**. The numerical experiment records are preserved, and their accompanying descriptions have been corrected. Older commits and archived figures may retain the original release-time annotations.

[Original release figures](docs/figures/progress_v080_hero.svg) · [Cross-engine progression](docs/figures/progress_all_engines.png) · [From-scratch comparison](docs/figures/v080_speedrun_vs_1B.png) · [Endless Mode](docs/figures/v080_endless_mode.png)

To evaluate the current White policy, use the [pinned Engine 0.9.0 quick start](#evaluate-the-published-engine-090-white-policy) below. The [0.8 guide](docs/RELEASE_0.8.0.md) retains its versioned reproduction commands. The **Open in Colab** badge opens the training notebook from `main`.

Training connects to the Rust engine in-process through the `joker_core` PyO3 extension (`fast_ppo.py`), or over gRPC through Stable-Baselines3; see [docs/REFERENCE.md](docs/REFERENCE.md#architecture). The [research log](docs/RESEARCH_LOG.md) and `results/` record experiment configurations and outcomes, including failed runs.

## Historical: Engine 0.8.0 published results

- **Published white-stake policy — `v080_boss_arch6_200M`:** four deterministic evaluation streams (`20261211`, `42`, `999999`, `7777777`) each contain 1,024 games: **711, 711, 714, and 718 wins**, respectively. The combined result is **69.68%**. A separate stochastic evaluation on stream `20261211` gives **67.0%**. This run's final training throughput was **262.2k steps/s**; the separate `v080_champ_s4_300M` run reached **272.3k steps/s**.
- **From random initialization — `v080_scratch_macro_100M`:** `PLAY_BEST` + `DISCARD_BEST`, `--disable-action-types 0 1 2 --relevant-heads`, `terminal_focus.json`, `γ=0.995`, cosine LR, and PPG=2 produced **20.5%** at 25M steps, **41.0%** at 50M, and **47.9%** at 100M. The recorded wall time is **747 seconds**. The earlier “about 10 minutes” label is a training-throughput approximation, not the full run's wall time.
- **Endless evaluation without Endless-specific training:** the published policy reached a **median Ante of 10**, a **maximum Ante of 11**, and a maximum single-hand score of **4,427,691** across **1,024 games**. The 100M from-scratch policy also reached Ante 11, with a maximum single hand of **1,170,058**.
- **Historical Gold Stake limitation:** `v080_gold_stake_200M` won **1 / 1,024 games**, with mean Ante **3.468**. The separately published 0.9 Gold policies and their denominators are listed above.

The earlier **“40×”** comparison means that the 0.8 system reached 20.5% at 25M steps, compared with 19.7% after 1B steps for the 0.6 baseline. Engine behavior, macro actions, rewards, and training settings changed together; it is a **cross-system comparison**, not an isolated 40× improvement in the learning algorithm. Macro actions also change what one environment step represents.

**[Engine 0.8.0 release and reproduction guide](docs/RELEASE_0.8.0.md)** ([繁體中文](docs/RELEASE_0.8.0.zh-TW.md)) · [Raw evaluations](results/2026-12-14_v080_release.json) · [Raw Endless results](results/2026-12-14_endless_v080.json)

## Historical: Engine 0.7.0 and Stage-2/3 (19.7% → 69.7%)

These historical experiments combine reward changes, engine changes, and subsequent fine-tuning. Their reported Red Deck / White Stake results describe those combined configurations; they do not isolate a single change. Actual evaluation counts are recorded in each JSON file (the 0.7 multi-stream evaluations contain 1,024 games per stream).

1. **Stage-2 terminal fine-tuning on unchanged Engine 0.6.0 (19.7% → 37.2%)**: `configs/reward/terminal_focus.json` (zero shop/reroll/sell penalties), fresh starts and 60-iter critic warmup reached **37.2%** after 150M further steps (~9 min on L4). The default-reward reference reached 25.0%, but it used Ante ≥ 5 archive restarts and 30-iter warmup, so the difference cannot be attributed to reward alone ([recorded configurations](results/2026-12-13_stage2_v060.json)).
2. **Engine 0.7.0 Boss-legal smart `PLAY_BEST` + Amber-Acorn-safe Joker optimal ordering (37.2% → 47.9% zero-shot)**: lifted the same 0.6.0 weights by **+10.7 percentage points** with zero training ([results/2026-12-13_v070_zeroshot.json](results/2026-12-13_v070_zeroshot.json)).
3. **Longer-horizon configurations and Stage-3 low-LR polish (47.9% → 63.6% → 69.7%)**: the `γ=0.995` and `γ=0.99` configurations recorded 61.2% and 52.3% at 200M (**8.9 percentage points apart**). Critic warmup also differed (80 vs 40 iterations), as did the total training horizon (400M vs 200M) used by the entropy schedule; this comparison does not isolate gamma. The longer run reached **63.6%** at 350M, and Stage-3 polish (`γ=0.997`, `LR=2e-5`) reached **69.7%** (`mean_ante 7.373`, `Ante≥2 98.2%`, `Ante≥3 96.0%`; **68.19% across 4,096 games** from four evaluation streams, stochastic **65.3%**). See [recorded runs and evaluations](results/2026-12-13_v070_stage2_stage3.json).

**What the 69.7% agent learned:** Ante 1 Small Blind deaths dropped to **0/1,024 (0.0%)**; **79.0%** of runs reach Ante 8 Boss and **88.3%** clear it; Violet Vessel hazard dropped from 87.2% → **36.4%** and Verdant Leaf from 43.2% → **3.5%**. Rerolls jumped to **15.0/game**, cycling temporary Jokers (Ice Cream, Chaos the Clown, Golden Joker) into xMult finishers (**Ramen**, **Throwback**, **Card Sharp**) and scaling pairs (**Mercury** ×1,409) with **The Hermit** (×1,084) / **Temperance** (×956) and **Director's Cut** (×308).

**[Engine 0.7.0 Release, Reproduction Guide & Champion Behavior Report](docs/RELEASE_0.7.0.md)** ([繁體中文](docs/RELEASE_0.7.0.zh-TW.md)) · All 97 new Stage-2/0.7.0 files are SHA-256 verified on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints).

## Historical: Engine 0.6 release

The recorded evaluation was 197/1,000 wins, Red Deck / White Stake, evaluation seed 20261211; the policy was trained with seed 0. See the [1B learning curve](results/2026-12-13_v060_silu_2x256_1B.json) and [51-run recovery record](results/2026-12-13_colab_recovery.json). Both recovery scripts passed read-back verification; the full checkpoint is byte-identical, and all 18 state-dict tensors match. Cross-engine scores are descriptive, not a controlled ablation.

## Highlights

- **Biggest single gain:** telling the agent which cards form the best hand (engine 0.4) took mean ante at 100M steps from 1.73 to 3.98 and first-blind deaths from 34% to under 2%.
- **Choose a versioned policy for the task:** the Hub `latest_policy` describes **0.9.0** White, Gold and Endless artifacts. The historical **0.8.0** White policy retains **2,854 / 4,096 wins (69.68%)** under its own setup. The Hub root `weights` / `default_checkpoint` still refer to legacy 0.4 assets; use explicit versioned paths for current policies.

## Historical behavior: engine 0.6

In 197 winning games, Pair (29.7%) and Two Pair (28.9%) account for 58.6% of played hands (High Card fell from 43% in 0.4.0 to 11.9%), `PLAY_BEST` is 26.8% of all actions, and mean final cash in wins is $161.64. Across all 1,000 games, Ice Cream is bought 235 times and sold 160 times; Ante 1 Small Blind deaths are down to 0.7%, while Violet Vessel (87.2% hazard) is the steepest remaining wall. Read the full [0.6 behavior & boss-hazard report](docs/BEHAVIOR_V060_1B.md) (with its first recorded win).

**[Engine 0.6.0 Release & Reproduction Guide: load the historical 0.6 policy, reproduce its evaluation/training, and inspect all 20 runs](docs/RELEASE_0.6.0.md).**

## Historical behavior: engine 0.4.0 (1B steps)

From 1,000 games of the 1B-step agent ([docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md), with one won game told ante by ante; data in [results/2026-12-12_behavior_1B.json](results/2026-12-12_behavior_1B.json)):

- It wins with flat mult and chips, not with poker hands: 43% of the hands in won games are High Card and 39% Pair.
- Most bought jokers: Banner, Abstract Joker, Blue Joker, Green Joker, Misprint, Swashbuckler, Raised Fist, Gros Michel, Ice Cream, Supernova. Green Joker is still held at the end of 31 of the 45 wins.
- It hoards money: won games end with $150 on average (interest stops at $25); Bootstraps and Bull, which scale with money, are common in wins.
- Planets for the hand it plays (Mercury = Pair is used most); Hieroglyph is the most bought voucher.

## Quick start

### Evaluate the published Engine 0.9.0 White policy

Use a fresh directory, Rust, Python 3.10+, and PyTorch. These commands pin the released source commit and an immutable Hub revision containing the checkpoint. They evaluate the full `.pt` file, which includes the architecture and action settings needed by `eval_compare.py`; a bare `.safetensors` file is not a drop-in input for that script.

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v090
cd joker-guide-v090
git checkout --detach 0eafbdb2d387eb078a17e4dda8a807b111d63b54
python -m pip install maturin huggingface_hub safetensors
python -m pip install -e ./python-env
cd rust-engine/py
maturin build --release --out ../../dist/wheels
cd ../..
python -m pip install --force-reinstall dist/wheels/joker_core-*.whl

python - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download
checkpoint = hf_hub_download(
    repo_id="Soane/joker-guide-checkpoints",
    filename="v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt",
    revision="b29cf66f246d995dae158726c34365e0677635ab",
    local_dir="checkpoints",
)
assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == "282e7bd5aa291cb74ecf639651a0fa0fffc1393dc264f934afebe8b6f883c09b"
PY

PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt \
  --deck red --stake white --episodes 1000 --n-envs 100 \
  --seed 20261211 --deterministic
```

**Evaluation setup:** this explicitly requests 1,000 games from 100 environments. The published records contain 1,000 actual games per ordinary-mode stream; they do not preserve every historical environment-count argument, so this example makes that choice explicit. The pinned checkpoint stores its `smart_tarot` and disabled-action settings, which `eval_compare.py` restores.

The command evaluates the canonical `20261211` deterministic stream, whose archived result is **686/1,000 (68.6%)**. Omit `--deterministic` for a separate stochastic evaluation (**661/1,000** in the archive). To use all five published seed labels, repeat with `1000001`, `20260707`, `7777777`, `9999999` and `20261211`; aggregate the returned wins and actual episodes. One command does not reproduce a five-stream mean. Keep engine, checkpoint, environment count, device, seed and action-selection mode with every new result. See the [0.9 release guide](docs/RELEASE_0.9.0.md) for Gold and Endless policies.

### Train a custom policy (in-process engine, PyTorch)

After the setup above, the following is a general training example. For the published 100M configuration, use the [0.8 reproduction recipe](docs/RELEASE_0.8.0.md#6-train-the-100m-from-scratch-configuration). The CUDA-specific flags require a CUDA GPU; CPU training needs those flags removed.

```bash
# train (no gRPC server needed)
PYTHONPATH=python-env/src python -m joker_env.fast_ppo --backend pyo3 --deck red --stake white \
  --n-envs 1024 --n-steps 16 --batch-size 2048 --n-epochs 3 --net-arch 512 512 256 \
  --cuda-graph --amp --compile-update --compile-policy --double-buffer --compact-obs --zero-copy \
  --timesteps 50000000 --out runs/fast1

# evaluate / compare with an SB3 checkpoint on identical games
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast runs/fast1/ckpt_latest.pt --episodes 1000
```

Output goes to `--out`: `ckpt_latest.pt` (training resumes from it automatically), `ckpt_<steps>.pt` every `--save-interval` steps (default 1,048,576), and TensorBoard logs in `tb/`. Use `--reward-config configs/reward/<name>.json` to train with another reward config; the config is stored in the checkpoint.

Colab: `notebooks/colab_train.ipynb` (uses `fast_ppo`).

### As a Gymnasium environment (bring your own algorithm)

After installing `joker_core` as above:

```python
import gymnasium as gym
import joker_env  # registers JokerGuide/Balatro-v0

env = gym.make("JokerGuide/Balatro-v0", deck="red", stake="white")  # optional: reward_config="configs/reward/minimal.json"
obs, info = env.reset(seed=0)
mask = info["action_mask"]           # 78 bools (engines 0.8–0.10): 19 action types across 23 heads; also env.action_masks()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

It works with sb3-contrib's `MaskablePPO` as is. At the end of a game `info` holds `win`, `ante`, `episode_return` and `episode_length`.

### gRPC path (SB3 MaskablePPO)

```bash
./scripts/setup.sh                   # checks Python/Rust, builds the engine, installs python-env
# or by hand:
cd rust-engine && cargo build --release && cd ..
cd python-env && pip install -e . && cd ..

./train.sh 4 --timesteps 100000
```

`setup.sh` does not build `joker_core`; for the fast path use the maturin step above. See [INSTALL.md](INSTALL.md) for installation details and troubleshooting.

## Documentation

| | |
|---|---|
| [docs/REFERENCE.md](docs/REFERENCE.md) | architecture, results by engine version, training speed, observation and actions, rewards, training scripts and flags, project structure, tests |
| [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) | every experiment (including failures), findings, how to add a record |
| [docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md) | historical engine 0.4 behavior report |
| [docs/BEHAVIOR_V060_1B.md](docs/BEHAVIOR_V060_1B.md) | engine 0.6 behavior & boss-hazard analysis, with one won game ([繁體中文](docs/BEHAVIOR_V060_1B.zh-TW.md)) |
| [docs/RELEASE_0.10.0.md](docs/RELEASE_0.10.0.md) | engine 0.10: `--auto-forced`, Grandmaster 1.0.1o legal rules, MSE vs HL-Gauss ablation, 5-stage Plasma curriculum, 40-bucket Endless AMS, exact CRN & architecture audit ([繁體中文](docs/RELEASE_0.10.0.zh-TW.md)) |
| [docs/RELEASE_0.9.0.md](docs/RELEASE_0.9.0.md) | engine 0.9: five-stream evaluations, checkpoint-specific Endless results, Gold policies, loading commands and mutation-testing limits ([繁體中文](docs/RELEASE_0.9.0.zh-TW.md)) |
| [docs/RELEASE_0.8.0.md](docs/RELEASE_0.8.0.md) | engine 0.8 release, 69.68% over 4,096 evaluation games, from-scratch results & Endless Mode ([繁體中文](docs/RELEASE_0.8.0.zh-TW.md)) |
| [docs/RELEASE_0.7.0.md](docs/RELEASE_0.7.0.md) | engine 0.7 release, 69.7% champion reproduction, multi-seed audit & behavior analysis ([繁體中文](docs/RELEASE_0.7.0.zh-TW.md)) |
| [docs/RELEASE_0.6.0.md](docs/RELEASE_0.6.0.md) | engine 0.6 release & reproduction guide, all 20 runs, archival status ([繁體中文](docs/RELEASE_0.6.0.zh-TW.md)) |
| [docs/EVALUATION.md](docs/EVALUATION.md) | JG-Eval v1, the fixed evaluation protocol |
| [docs/AUDIT_FULL.md](docs/AUDIT_FULL.md) | rule audit against the game, engine version history |
| [docs/STATE_MACHINE_AUDIT.md](docs/STATE_MACHINE_AUDIT.md), [docs/MUTATION_TESTING.md](docs/MUTATION_TESTING.md) | state machines, hidden state, mutation testing |
| [INSTALL.md](INSTALL.md) | installation and troubleshooting |

## License

MIT — see [LICENSE](LICENSE). The license covers this repository's code only, not Balatro itself.

## Requirements

- Rust: a recent stable toolchain (`Cargo.toml` alone needs 1.74+); `protoc` is bundled (set `PROTOC` to use your own)
- Python 3.10+
- Python packages: `torch`, `gymnasium`, `numpy`, `stable-baselines3`, `sb3-contrib`, `grpcio`, `grpcio-tools`, `protobuf`, `tensorboard` (see `python-env/pyproject.toml`)
- Fast path: `maturin` to build `joker_core`; a CUDA GPU for `--cuda-graph` / `--amp`
