# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[繁體中文版本](README.zh-TW.md)

> **Unofficial fan project.** Not affiliated with or endorsed by LocalThunk or Playstack. Balatro is their game; this repository re-implements its rules for research and contains no game code or assets. Please buy the game.

**A fast, rule-audited reinforcement-learning base for Balatro.** The game's rules run in a Rust engine; PPO trains against it in-process at up to **281k steps per second** on a Colab L4. All Engine 0.6.0, 0.7.0, 0.8.0, 0.9.0 & 0.10.0 checkpoints, single-file `safetensors` weights, Endless Mode & Gold Stake runs, screening/ablation runs, exact-CRN evaluations, logs, and figures are published and SHA-256 verified on the Hub.

![Joker Guide RL v0.10.0: 70.40% White Peak · Endless 6× Ante ≥ 12 & 5.50M Plasma · 5-Stage Curriculum · Exact CRN · 100% Core Mutation Audited](docs/figures/progress_v0100_hero.svg)

[Cross-engine progression (0.3.1 → 0.10.0)](docs/figures/progress_all_engines.png) · [0.10.0 Ablations & Architecture Audit](docs/figures/v0100_ablation_and_arch.png) · [Endless Mode Red vs Plasma (Ante 12 / 14.89M)](docs/figures/v090_endless_red_vs_plasma.png) · [Gold Stake Progression (8.25×)](docs/figures/v090_gold_stake_comparison.png) · [40× From-Scratch Speedrun](docs/figures/v080_speedrun_vs_1B.png)

| Best agent | Speed & Sample Efficiency | Fidelity | Reproducible |
|---|---|---|---|
| **70.40% all-time JG-Eval v1 peak** (`v010_white_red_mse_100M`, 68.54% 5-seed mean, -13.6% decision steps via `--auto-forced`; 0.9.0 **70.2%** / **68.8% stoch**; 0.8.0 **69.65%** 4-seed); **Endless Mode 0.6% Ante ≥ 12 (6× vs 0.9.0)** & **Plasma 5.50M hand / 9.3% Ante ≥ 11** (0.9.0 Red **14.89M**); **5-Stage Plasma Curriculum** (Black 14.2% → Blue 15.0% → Purple 4.0% → Gold 0.70%–0.86%) | **40× faster from scratch** (**20.5%** in 25M / **47.9%** in 100M); **258–281k FPS** on L4; `--auto-forced` cuts episode length **13.6%–19.2%** (**~155–168k raw steps/s** on T4) | **393** rules audited against 1.0.1o; all 150 jokers; **437/437** Rust tests & **50/50** Python tests; **`cargo-mutants` 53/53 core 0.10.0 & 80/80 0.7–0.9 killed (100%)** | fixed protocol ([JG-Eval v1](docs/EVALUATION.md)) + **exact per-seed CRN Paired Bootstrap & McNemar**, 5-seed 5,000-game audits, [RESEARCH_LOG.md](docs/RESEARCH_LOG.md), **563** SHA-256 files on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) |

Try it: the **Open in Colab** badge builds the engine and trains on a Colab GPU; the [Hugging Face page](https://huggingface.co/Soane/joker-guide-checkpoints) loads the strongest agent in a few lines.

A reinforcement-learning project for Balatro. The game runs in a Rust engine; training runs in Python. They connect in-process (the `joker_core` PyO3 extension, used by `fast_ppo.py`) or over gRPC (Stable-Baselines3); see [docs/REFERENCE.md](docs/REFERENCE.md#architecture).

Rules are re-implemented from the game's 1.0.1o code and audited item by item; every training run, including failed ones, is recorded with its command, commit, hardware, hashes and a fixed evaluation (JG-Eval v1).

## Engine 0.10.0 Release: Zero-Alloc Speedups, Grandmaster Legal Rules, Exact CRN, 5-Stage Curriculum & Architecture Audit

- **Zero-Allocation Fast Path & Forced-Action Auto-Advance (`--auto-forced`)**: `write_action_mask_bool` and `step_env_info_fast` remove per-step Rust allocations and unused shaping computations, while `--auto-forced` skips unambiguous single-choice transitions (`CASH_OUT`, unskippable Boss `SELECT_BLIND`), cutting mean episode decision length by **13.6%–19.2%**.
- **100% Legal Balatro 1.0.1o Grandmaster Rules (`play_best.rs` & `step.rs`)**: `Brainstorm` slot-0 + dual `Blueprint+Brainstorm` chaining, phase-aware copying (`Burglar`, `Riff-Raff`, `Cartomancer`, `Marble Joker`, `Burnt Joker`, `DNA`, `Perkeo`), legal pre-play hand ordering (`Photograph+HangingChad`, `+Mult` left of `Glass`/`Polychrome`, `ShootTheMoon`/`RaisedFist` left of `Steel`/`Baron`), `DNA` Hand-1 clone, `RideTheBus`/`Obelisk`/`TheOx`/`TheTooth` protection, and `Blackboard`/`Bloodstone` suit-index fixes.
- **White Stake Value-Head Ablation (`MSE` vs `HL-Gauss + Hazard`, 5,000 Unseen Games)**:
  - `v010_white_red_mse_100M` (`256×2 MLP`, **MSE**, `γ=0.997`): **new all-time single-seed peak `70.40%`** (`seed=9999999`, `mean_ante 7.39`, `Ante≥2 98.3%`), **68.54%** 5-seed mean (`mean_len 145.3`), exact CRN vs 0.9.0 `+1.40 pp` (`p=0.5049`).
  - Controlled comparison proves continuous **MSE** beats 51-bin **HL-Gauss** (`64.96%`) by **+3.58 pp** on Welford-bounded `terminal_focus` rewards, while HL-Gauss stabilizes unbounded Endless Mode and multi-stake curricula.
- **Endless Mode 40-Bucket AMS (`HL-Gauss`, 1,024 Games, `seed=1000001`)**:
  - **Red Deck (`v010_endless_red_ams_150M`)**: **`0.6%` reach Ante ≥ 12 (6× Engine 0.9.0's `0.1%`!)**, `max_ante 12`, `max_hand 9,378,281`, `P95 849,469`.
  - **Plasma Deck (`v010_endless_plasma_ams_150M`)**: **new Plasma records** — **`5,499,025` max single-hand score** (@50M), **`9.3%` Ante ≥ 11** (@50M), and **`592,208` P95 single-hand** (@100M).
- **5-Stage Plasma Stake Curriculum & Architecture Audit (100% NaN-Free via Clamped `--dynamic-loss-scale` & Hard `torch.isfinite` Save Gate)**:
  - **Plasma Curriculum (`HL-Gauss + Hazard 0.15`)**: Black **14.20%** → Blue **15.00%** → Purple **4.00%** → Gold AMS **0.70%** → Gold Terminal **0.70%** 5-seed mean (`mean_ante 4.74`, `Ante≥2 98.3%`).
  - **Architecture Audit**: `DeepSets 512×2` (1.80M params) hits `4.70%` Blue / **`0.00%` Gold** (sum-pooling loses pairwise shop-vs-joker identity), whereas a 2-layer Pre-LN **Entity Self-Attention Transformer** (0.81M params) reaches **`mean_ante 4.78` / `97.5%` Ante ≥ 2 / `0.30%` win in just 5M scratch steps** (~4× early sample efficiency vs MLP at ~11× step cost → concrete roadmap for an **Event-Driven Shop-Only Entity Transformer** in `0.11.0`).
- **Exact Per-Seed CRN & 100% Core Mutation Kill Rate**: `eval_compare.py` strictly aligns episodes by explicit `seed` ID for Paired Bootstrap 95% CIs and exact McNemar's tests; `cargo-mutants 27.1.0` killed **53/53 (100.0%)** core 0.10.0 mutants with **437/437** Rust tests & **50/50** Python tests passing ([docs/MUTATION_TESTING.md](docs/MUTATION_TESTING.md)).

**[Engine 0.10.0 Release, Ablation, Curriculum & Architecture Audit Guide](docs/RELEASE_0.10.0.md)** ([繁體中文](docs/RELEASE_0.10.0.zh-TW.md)) · [results/2026-12-14_v0100_release.json](results/2026-12-14_v0100_release.json) · [results/2026-12-14_endless_v0100.json](results/2026-12-14_endless_v0100.json)

## Engine 0.9.0 Release: Smart Consumables, Endless Mode Ante 12 (14.89M Hand), Gold Stake 8.25× & Mutation Audit

- **Smart Consumable Auto-Targeting (`--smart-tarot`) & White Stake Peak (`v090_white_smart_tarot_200M`)**: unlocks all 18 hand-targeted Tarots & Spectrals in pure-macro mode (`Death` with legal hand swap, `Chariot`, `Justice`, `Hanged Man`, `Strength` Q→K, `Deja Vu`, `Cryptid`, `Aura`, etc.), reaching a **new all-time JG-Eval v1 peak of 70.2%** (`seed=1000001`, `mean_ante 7.40`), a **new all-time stochastic record of 68.8%** (+1.8 pp over 0.8.0), and **68.76%** across 5 disjoint seeds (5,000 unseen games).
- **Endless Mode Breakthrough (`--endless`, Ante 38→39 `naneinf` clear & 6,000-step cap)**:
  - **Red Deck (`v090_endless_red_250M`)**: **first Ante 12 clears**, **20.4% reach Ante ≥ 11** (2.5× Engine 0.8.0), **57.4% Ante ≥ 10**, **79.9% Ante ≥ 8** (@150M), and **14,889,985 single-hand score** (@100M, **3.4×** Engine 0.8.0; **130.5M total run score**; P95 single-hand **962,348**).
  - **Plasma Deck (`v090_endless_plasma_300M`)**: **80.9% reach Ante ≥ 8**, **65.2% beat Ante 8** (monotonically climbing from 53.0%→65.2% under 2× Plasma blind scaling), **first Plasma Ante 12 clear** (@250M, beating the 28.8M Ante 11 Boss), and **5,026,564 max single-hand score**.
- **Gold Stake (Hardest Difficulty) — Eliminated Stalling & 8.25×–8.6× Gain**:
  - **Plasma Gold Stake (`v090_plasma_gold_terminal_100M`)**: **0.86% 5-seed 5,000-game mean** (43/5,000 wins, peak **1.0%**), **mean Ante 4.83**, **98.1% Ante ≥ 2**, **91.7% Ante ≥ 3** (**8.6×** Engine 0.8.0's 0.1% stalled baseline).
  - **Red Gold Stake (`v090_gold_terminal_200M`)**: **0.82% 5-seed 5,000-game mean** (41/5,000 wins, peak **1.3%**), **mean Ante 4.45**, **93.4% Ante ≥ 2** (vs 0.10% for the from-scratch PPG ablation `v090_red_gold_scratch_200M`, proving White→Gold transfer drives an 8.25× boost).
- **Full `cargo-mutants 27.1.0` Mutation Testing (`0.7.0–0.9.0`)**: **80/80 core engine non-equivalent mutants killed (100%)**, dead branch removed in `smart_discard_best_mask`, **425/425** Rust unit & property tests passing ([docs/MUTATION_TESTING.md](docs/MUTATION_TESTING.md)).

**[Engine 0.9.0 Release, Endless Mode, Gold Stake & Mutation Guide](docs/RELEASE_0.9.0.md)** ([繁體中文](docs/RELEASE_0.9.0.zh-TW.md)) · [results/2026-12-14_v090_release.json](results/2026-12-14_v090_release.json) · [results/2026-12-14_endless_v090.json](results/2026-12-14_endless_v090.json)

## Engine 0.8.0 Release: 40× Faster From-Scratch, 69.65% 4-Seed Record & Endless Mode (Ante 11 / 4.43M Hand)

- **40× faster from scratch (`v080_scratch_macro_100M`)**: starting from random weights (0 pretraining) with `PLAY_BEST` + `DISCARD_BEST` (`--disable-action-types 0 1 2 --relevant-heads`), `terminal_focus.json`, `γ=0.995`, Cosine LR, and PPG=2 reached **20.5%** in 25M steps (2.5 min — beating 1B 0.6.0's 19.7% in 40× fewer steps!), **41.0%** at 50M, and **47.9%** at 100M (10 min).
- **New 4-seed unseen generalization record (`v080_boss_arch6_200M`)**: **69.65% deterministic mean** across 4,000 disjoint games (`seed=20261211`: 69.4% det / **67.0% stoch**, `seed=42`: 69.4%, `seed=999999`: 69.7%, `seed=7777777`: **70.1%**), at **272.3k FPS** (+27% faster than 0.7.0 via pruned `smart_play_best_mask`).
- **Endless Mode (`BatchEnv(endless=True)`, zero Endless training)**: **median Ante 10** (`53.4%` reach Ante 10+, `8.7%` reach **Ante 11**), **max single-hand score `4,427,691` chips** (run total `28.3M`). Even the 10-min 100M scratch model reaches **Ante 11 / `1,170,058` chips**!

**[Engine 0.8.0 Release, Speedrun & Endless Mode Guide](docs/RELEASE_0.8.0.md)** ([繁體中文](docs/RELEASE_0.8.0.zh-TW.md)) · [results/2026-12-14_v080_release.json](results/2026-12-14_v080_release.json) · [results/2026-12-14_endless_v080.json](results/2026-12-14_endless_v080.json)

## Engine 0.7.0 Release & Stage-2/3 Breakthrough (19.7% → 69.7%)

Combining three clean, individually ablated upgrades lifted JG-Eval v1 win rate (1,000 games, Red Deck / White Stake, deterministic) by **3.54×** over the 0.6.0 1B baseline (and **15.5×** over 0.4.0 1B):

1. **Stage-2 terminal fine-tuning on unchanged Engine 0.6.0 (19.7% → 37.2%)**: switching from legacy shaping to `configs/reward/terminal_focus.json` (zero shop/reroll/sell penalties) + 60-iter critic warmup jumped win rate by **+17.5%** in 150M steps (~9 min on L4) vs 25.0% for the matched default-reward control ([results/2026-12-13_stage2_v060.json](results/2026-12-13_stage2_v060.json)).
2. **Engine 0.7.0 Boss-legal smart `PLAY_BEST` + Amber-Acorn-safe Joker optimal ordering (37.2% → 47.9% zero-shot)**: lifted the same 0.6.0 weights by **+10.7%** with zero training ([results/2026-12-13_v070_zeroshot.json](results/2026-12-13_v070_zeroshot.json)).
3. **Long-horizon discount factor (`γ = 0.99 → 0.995 → 0.997`) + Stage-3 low-LR polish (47.9% → 63.6% → 69.7%)**: in a controlled 200M comparison on Engine 0.7.0, `γ=0.995` beat `γ=0.99` by **+8.9%** (61.2% vs 52.3%), reached **63.6%** at 350M, and Stage-3 polish (`γ=0.997`, `LR=2e-5`) reached **69.7%** (`mean_ante 7.373`, `Ante≥2 98.2%`, `Ante≥3 96.0%`; **68.19% mean across 4,000 disjoint unseen games** across 4 seeds, stochastic JG-Eval **65.3%**). See [results/2026-12-13_v070_stage2_stage3.json](results/2026-12-13_v070_stage2_stage3.json).

**What the 69.7% agent learned:** Ante 1 Small Blind deaths dropped to **0/1,024 (0.0%)**; **79.0%** of runs reach Ante 8 Boss and **88.3%** clear it; Violet Vessel hazard dropped from 87.2% → **36.4%** and Verdant Leaf from 43.2% → **3.5%**. Rerolls jumped to **15.0/game**, cycling temporary Jokers (Ice Cream, Chaos the Clown, Golden Joker) into xMult finishers (**Ramen**, **Throwback**, **Card Sharp**) and scaling pairs (**Mercury** ×1,409) with **The Hermit** (×1,084) / **Temperance** (×956) and **Director's Cut** (×308).

**[Engine 0.7.0 Release, Reproduction Guide & Champion Behavior Report](docs/RELEASE_0.7.0.md)** ([繁體中文](docs/RELEASE_0.7.0.zh-TW.md)) · All 97 new Stage-2/0.7.0 files are SHA-256 verified on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints).

## Engine 0.6 release

The recorded evaluation was 197/1,000 wins, Red Deck / White Stake, seed 0. See the [1B learning curve](results/2026-12-13_v060_silu_2x256_1B.json) and [51-run recovery record](results/2026-12-13_colab_recovery.json). Both recovery scripts passed read-back verification; the full checkpoint is byte-identical, and all 18 state-dict tensors match. Cross-engine scores are descriptive, not a controlled ablation.

## Highlights

- **Biggest single gain:** telling the agent which cards form the best hand (engine 0.4) took mean ante at 100M steps from 1.73 to 3.98 and first-blind deaths from 34% to under 2%.
- **Which engine:** Engine **0.10.0** (`v0100_release/`) holds the all-time single-seed JG-Eval v1 peak (**70.40%** on `seed=9999999`, **68.54%** 5-seed mean with `-13.6%` fewer decision steps), Red Endless Ante ≥ 12 frequency (**0.6%**, 6× vs 0.9.0), Plasma Endless single-hand (**5.50M**), Ante ≥ 11 (**9.3%**), and P95 (**592k**) records, plus exact per-seed CRN evaluation and the 5-stage Plasma curriculum & architecture audit; Engine **0.9.0** (`v090_release/`) holds the highest stochastic White Stake (**68.8%**), Red Endless single-hand (**14.89M**), and Gold Stake 5-seed (**0.86% Plasma / 0.82% Red**, peak **1.3%**) records; Engine **0.8.0** (`v080_release/`) holds the highest 4-seed White Stake deterministic mean (**69.65%**). All **563** files (checkpoints, single-file `safetensors` weights, logs, diagnostics, and figures) are SHA-256 verified on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints); the Hub root `config.json` keeps legacy 0.4.0 weights for backwards compatibility and sets `latest_policy` to **0.10.0**.

## What the engine 0.6 agent does

In 197 winning games, Pair (29.7%) and Two Pair (28.9%) account for 58.6% of played hands (High Card fell from 43% in 0.4.0 to 11.9%), `PLAY_BEST` is 26.8% of all actions, and mean final cash in wins is $161.64. Across all 1,000 games, Ice Cream is bought 235 times and sold 160 times; Ante 1 Small Blind deaths are down to 0.7%, while Violet Vessel (87.2% hazard) is the steepest remaining wall. Read the full [0.6 behavior & boss-hazard report](docs/BEHAVIOR_V060_1B.md) (with its first recorded win).

**[Engine 0.6.0 Release & Reproduction Guide: load the latest policy, reproduce JG-Eval/training, and inspect all 20 runs](docs/RELEASE_0.6.0.md).**

## Historical behavior: engine 0.4.0 (1B steps)

From 1,000 games of the 1B-step agent ([docs/BEHAVIOR_1B.md](docs/BEHAVIOR_1B.md), with one won game told ante by ante; data in [results/2026-12-12_behavior_1B.json](results/2026-12-12_behavior_1B.json)):

- It wins with flat mult and chips, not with poker hands: 43% of the hands in won games are High Card and 39% Pair.
- Most bought jokers: Banner, Abstract Joker, Blue Joker, Green Joker, Misprint, Swashbuckler, Raised Fist, Gros Michel, Ice Cream, Supernova. Green Joker is still held at the end of 31 of the 45 wins.
- It hoards money: won games end with $150 on average (interest stops at $25); Bootstraps and Bull, which scale with money, are common in wins.
- Planets for the hand it plays (Mercury = Pair is used most); Hieroglyph is the most bought voucher.

## Quick start

### Fast path (in-process engine, PyTorch)

Needs Rust, Python 3.10+, PyTorch and [maturin](https://www.maturin.rs/). A CUDA GPU is needed for `--cuda-graph` / `--amp`; without one, drop those flags and training runs on CPU.

```bash
pip install maturin
pip install -e ./python-env           # torch, gymnasium, sb3, grpcio, ...
# build the in-process engine
cd rust-engine/py && maturin build --release -o /tmp/wheels && pip install /tmp/wheels/joker_core-*.whl && cd ../..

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
mask = info["action_mask"]           # 78 bools (engine 0.8–0.10): the 23 heads' masks concatenated; also env.action_masks()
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
| [docs/RELEASE_0.10.0.md](docs/RELEASE_0.10.0.md) | engine 0.10 release: `--auto-forced`, Grandmaster legal rules, 70.40% peak, 6× Endless Ante ≥ 12, 5-stage curriculum, exact CRN & architecture audit ([繁體中文](docs/RELEASE_0.10.0.zh-TW.md)) |
| [docs/RELEASE_0.9.0.md](docs/RELEASE_0.9.0.md) | engine 0.9 release: smart consumables (`--smart-tarot`), 70.2% peak / 68.8% stoch, Endless Ante 12 (14.89M), Gold Stake 8.25× & mutation audit ([繁體中文](docs/RELEASE_0.9.0.zh-TW.md)) |
| [docs/RELEASE_0.8.0.md](docs/RELEASE_0.8.0.md) | engine 0.8 release, 40× from-scratch speedrun, 69.65% 4-seed champion & Endless Mode ([繁體中文](docs/RELEASE_0.8.0.zh-TW.md)) |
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
