# Joker Guide RL

[![Tests](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml/badge.svg)](https://github.com/Sunalamye/joker-guide/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunalamye/joker-guide/blob/main/notebooks/colab_train.ipynb)
[![Hugging Face checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-checkpoints-yellow)](https://huggingface.co/Soane/joker-guide-checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[繁體中文版本](README.zh-TW.md)

> **Unofficial fan project.** Not affiliated with or endorsed by LocalThunk or Playstack. Balatro is their game; this repository re-implements its rules for research and contains no game code or assets. Please buy the game.

**A fast, rule-audited reinforcement-learning base for Balatro.** The game's rules run in a Rust engine; PPO trains against it in-process at up to 274k steps per second in the recorded 0.6 run. All Engine 0.6.0 checkpoints, single-file `safetensors` weights, screening runs, logs, and evaluations are published and SHA-256 verified on the Hub.

![Engine 0.6.0 learning curve, 1B steps](docs/figures/progress_v060_1B.svg)

[Cross-engine progression (0.3.1 → 0.6.0)](docs/figures/progress_all_engines.png) · [Historical curves (through 0.5)](docs/figures/progress_mean_ante_win_rate.png)

| Best agent | Speed | Fidelity | Reproducible |
|---|---|---|---|
| **37.2% wins** on Engine 0.6.0 (Stage-2 fine-tune, mean ante **6.571**, +17.5% over 19.7% 1B baseline in 9 min on L4); **47.9% zero-shot** on Engine 0.7.0 (mean ante **7.012**) | **127k–281k** env-steps/s end to end on a Colab T4 / L4; 178× SB3 over gRPC on the same T4 | **393** rules, numbers and effects checked against the game's 1.0.1o source; all 150 jokers | fixed protocol ([JG-Eval v1](docs/EVALUATION.md)), every run in the [research log](docs/RESEARCH_LOG.md), checkpoints and logs on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints) |

Try it: the **Open in Colab** badge builds the engine and trains on a Colab GPU; the [Hugging Face page](https://huggingface.co/Soane/joker-guide-checkpoints) loads the strongest agent in a few lines.

A reinforcement-learning project for Balatro. The game runs in a Rust engine; training runs in Python. They connect in-process (the `joker_core` PyO3 extension, used by `fast_ppo.py`) or over gRPC (Stable-Baselines3); see [docs/REFERENCE.md](docs/REFERENCE.md#architecture).

Rules are re-implemented from the game's 1.0.1o code and audited item by item; every training run, including failed ones, is recorded with its command, commit, hardware, hashes and a fixed evaluation (JG-Eval v1).

## Engine 0.6.0 Stage-2 Fine-Tuning & Engine 0.7.0 Preview

- **Engine 0.6.0 Stage-2 (`s2_terminal_fresh`, unchanged rules):** fine-tuning the 19.7% 1B checkpoint for 150M steps (~9 min on Colab L4) with `configs/reward/terminal_focus.json` (zero shop/reroll/sell penalties) + 60-iter critic warmup raised JG-Eval v1 (1,000 games, Red Deck / White Stake, deterministic) to **37.2% wins** (`mean_ante 6.571`, vs 25.0% for the matched default-reward control). All 4 runs (43 files, SHA-256 verified) are archived under `v060_stage2/` on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints); see [results/2026-12-13_stage2_v060.json](results/2026-12-13_stage2_v060.json).
- **Engine 0.7.0 zero-shot (`exp/engine-07`):** adding Boss-legal, Joker/hand-level-aware `PLAY_BEST` and Amber-Acorn-safe automatic Joker optimal ordering lifted the same 0.6.0 checkpoint zero-shot to **47.9% wins** (`mean_ante 7.012`); see [results/2026-12-13_v070_zeroshot.json](results/2026-12-13_v070_zeroshot.json). Cross-engine scores are descriptive, not a controlled single-engine ablation.

## Engine 0.6 release

The recorded evaluation was 197/1,000 wins, Red Deck / White Stake, seed 0. See the [1B learning curve](results/2026-12-13_v060_silu_2x256_1B.json) and [51-run recovery record](results/2026-12-13_colab_recovery.json). Both recovery scripts passed read-back verification; the full checkpoint is byte-identical, and all 18 state-dict tensors match. Cross-engine scores are descriptive, not a controlled ablation.

## Highlights

- **Biggest single gain:** telling the agent which cards form the best hand (engine 0.4) took mean ante at 100M steps from 1.73 to 3.98 and first-blind deaths from 34% to under 2%.
- **Which engine:** the best recorded 1B policy uses engine 0.6.0 (L4 checkout `687f4976e334a84903ba15accb86bf2dbcdb8907`, merged into `main`). Its single-file `model.safetensors`, all 10 checkpoints (100M–1B), the 3-layer 1B run (`v060_silu_1B/`), all 18 screening checkpoints (`screening_v060/`), and complete logs/TensorBoard archives (`logs/`) are published and SHA-256 verified on [Hugging Face](https://huggingface.co/Soane/joker-guide-checkpoints). The Hub root `config.json` still selects the legacy 0.4.0 policy for backwards compatibility and includes a `latest_policy` pointer to 0.6.0.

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
mask = info["action_mask"]           # 77 bools (engine 0.6): the 23 heads' masks concatenated; also env.action_masks()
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
