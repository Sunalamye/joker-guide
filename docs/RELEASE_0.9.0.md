# Joker Guide Engine 0.9.0: Release Notes and Reproduction Guide

[繁體中文版本](RELEASE_0.9.0.zh-TW.md) · [README](../README.md) · [GitHub release v0.9.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.9.0) · [Hugging Face artifacts](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/v090_release)

Engine **0.9.0** is published. Its White, Gold, and Endless policies serve different tasks and checkpoints. The White 150M checkpoint recorded **3,438 / 5,000 wins (68.76%)** across five deterministic evaluation streams. Red and Plasma Gold terminal checkpoints recorded **41 / 5,000 (0.82%)** and **43 / 5,000 (0.86%)**, respectively. Some Endless checkpoints reached Ante 12; this is not evidence that they cleared Ante 12 or the engine's Endless terminal boundary.

All measurements below come from archived simulator evaluations. Multiple evaluation seeds test one fixed checkpoint; they are not independent training runs, proof of absent memorization, or live-game replay validation. Training seeds, evaluation streams, action-selection modes, and actual sample counts are kept separate. Sources: [0.9 run configurations and evaluations](../results/2026-12-14_v090_release.json), [0.9 Endless records](../results/2026-12-14_endless_v090.json), [0.8 evaluations](../results/2026-12-14_v080_release.json), and [0.8 Endless records](../results/2026-12-14_endless_v080.json).

## 1. Engine changes and compatibility

The 0.9 observation and action layouts retain **608 compact observation values**, **78 action-mask values**, and **23 action heads** from 0.8. Matching 0.8 model architectures can therefore reuse that layout. Layout compatibility does not guarantee identical action semantics, game trajectories, or evaluation results; retain the engine version and checkpoint arguments with each evaluation.

- **Optional smart consumable targeting:** `--smart-tarot` / `smart_consumable_target` defaults to `false`. When enabled without a manual selection, the engine chooses targets using heuristics for **21 hand-targeted consumables: 15 Tarot and 6 Spectral types**. This includes Death's legal hand-position swap, enhancement and suit Tarots, and Deja Vu, Cryptid, Trance, Medium, Talisman, and Aura. Existing manual selections take precedence. These are engine-provided choices, not evidence that the neural policy learned individual-card targeting. See [`prepare_smart_consumable_selection`](../rust-engine/src/service/play_best.rs).
- **Endless training on the PyO3 path:** `--endless` enables training beyond the ordinary Ante 8 objective. The engine terminates Endless successfully after the Ante 38 Boss, and its step cap is 6,000. Those are implementation boundaries; the published evaluations reached at most Ante 12. See [`state.rs`](../rust-engine/src/service/state.rs) and [`step.rs`](../rust-engine/src/service/step.rs).
- **Expanded macro scoring heuristics:** `play_best.rs` accounts for Plasma score balancing and additional Joker/retrigger interactions, with hand-preservation heuristics for Baron and Steel Kings. The reward files [`endless_climb.json`](../configs/reward/endless_climb.json) and [`gold_climb.json`](../configs/reward/gold_climb.json) are available for the corresponding experiments.
- **Macro-only experimental policies:** the published 0.9 runs use `--disable-action-types 0 1 2 --relevant-heads --smart-tarot`. This disables SELECT, PLAY, and DISCARD while retaining PLAY_BEST and DISCARD_BEST. It prevents selection of the disabled SELECT action; lower average episode length alone does not establish that every form of stalling has disappeared.

The release records eight training runs with different initial weights, reward schedules, decks, and training seeds. White uses training seed **905**, Red/Plasma Endless use **903/904**, Red/Plasma Gold terminal use **902/907**, and the Red Gold scratch reference uses **908**. These training seeds are distinct from the evaluation seeds below. The comparisons do not isolate the causal effect of smart targeting, transfer initialization, or any single hyperparameter.

## 2. White Stake: one checkpoint, five evaluation streams

Checkpoint: `v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt`. The run name contains its planned 200M budget; the evaluated checkpoint is at **150,011,904 steps**.

| Evaluation seed | Deterministic wins / actual games | Win rate (Wilson 95% CI) | Mean Ante |
|---|---:|---:|---:|
| `1000001` | 702 / 1,000 | 70.2% [67.29, 72.95] | 7.397 |
| `20260707` | 678 / 1,000 | 67.8% [64.84, 70.62] | 7.240 |
| `7777777` | 698 / 1,000 | 69.8% [66.88, 72.57] | 7.302 |
| `9999999` | 674 / 1,000 | 67.4% [64.43, 70.23] | 7.236 |
| `20261211` | 686 / 1,000 | 68.6% [65.66, 71.40] | 7.323 |
| **Pooled deterministic evaluation** | **3,438 / 5,000** | **68.76%** | **7.2996** |

Stochastic evaluations are separate: `seed=1000001` recorded **688/1,000 (68.8%)**, and canonical `seed=20261211` recorded **661/1,000 (66.1%)**. They are not included in the 5,000-game deterministic total.

The **70.2%** deterministic and **68.8%** stochastic figures belong to `seed=1000001`. They are not new canonical JG-Eval v1 records. On canonical `20261211`, the archived 0.9 results are **686/1,000 (68.6%)** deterministic and **661/1,000 (66.1%)** stochastic. The historical 0.8 White checkpoint recorded **711/1,024 (69.43359375%)** and **686/1,024 (66.9921875%)**, respectively. Engine behavior and evaluation geometry differ; these are historical measurements, not a matched improvement estimate. The 0.8 four-stream result of **2,854/4,096 (69.677734375%)** also uses a different evaluation suite.

## 3. Endless: compare checkpoints separately

Each listed evaluation contains **1,024 actual games**. `Ante≥9` means reaching beyond the ordinary Ante 8 objective; it is not an Endless clear. The maximum Ante is the maximum reached, not the highest Boss defeated. The archived 0.9 summary does not preserve every historical environment-count argument; the reproduction example below explicitly chooses its environment count and seed.

| Engine / checkpoint | Mean Ante | Ante≥8 | Ante≥9 | Ante≥10 | Ante≥11 | Max reached | Max single-hand score | P95 single-hand score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8 Red reference | 8.6494 | 79.4922% | 68.1641% | 53.4180% | 8.6914% | 11 | 4,427,691 | 437,128.35 |
| Red 100M | 8.5518 | 73.9258% | 63.5742% | 51.2695% | 14.8438% | 12 | 14,889,985 | 756,167.25 |
| Red 150M | 8.8652 | 79.8828% | 67.5781% | 57.1289% | 18.3594% | 12 | 5,001,093 | 907,555.05 |
| Red 200M | 8.8682 | 79.7852% | 68.4570% | 57.0312% | 18.0664% | 12 | 5,170,995 | 897,087.75 |
| Red 250M | 8.8135 | 77.5391% | 68.4570% | 57.4219% | 20.4102% | 12 | 8,516,123 | 962,347.80 |
| Plasma 50M | 8.2363 | 69.9219% | 53.0273% | 34.0820% | 6.5430% | 11 | 5,026,564 | 522,729.00 |
| Plasma 250M | 8.5029 | 77.2461% | 59.9609% | 37.6953% | 8.3984% | 12 | 2,030,625 | 527,076.00 |
| Plasma 300M | 8.7021 | 80.8594% | 65.2344% | 42.1875% | 8.9844% | 11 | 1,876,900 | 551,980.95 |

The 0.8 reference is `v080_boss_arch6_200M/ckpt_200015872.pt`, evaluated with `seed=20261211` and no additional Endless training. Its exact mean Ante is **8.6494140625**; its Ante≥10 and Ante≥11 rates are **53.41796875%** and **8.69140625%**. The pinned individual records for [0.9 Red 100M](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/eval_endless_red_ckpt_100007936.json), [Red 250M](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/eval_endless_red_ckpt_250019840.json), and [Plasma 300M](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/eval_endless_plasma_ckpt_300023808.json) identify `seed=1000001`, 1,024 games, and deterministic actions. Those cross-version results are therefore not paired on the same evaluation seed.

For Red, the **14,889,985** single-hand peak and the **130,554,847** total score of that recorded run belong to the **100M** checkpoint. The **20.41015625%** Ante≥11 result belongs to **250M**, whose maximum single-hand score is **8,516,123**. The highest recorded mean Ante among the Red checkpoints is **8.8681640625 at 200M**. These values must not be combined into a single checkpoint's performance claim.

For Plasma, **250M** reached Ante 12 in **1/1,024** games, whereas **300M** reached at most Ante 11. The **5,026,564** single-hand peak belongs to **50M**, not the 300M checkpoint. All recorded Ante≥39 rates are zero. Decks, training configurations, and evaluation streams differ, so the table describes observed progression rather than a controlled Red-versus-Plasma comparison.

## 4. Gold Stake: counts and pooled metrics

The 0.8 reference uses **one** evaluation stream with 1,024 actual games. The 0.9 scratch reference uses **four** streams; the terminal policies use **five**. Means below are weighted by actual game count, without mixing checkpoints.

| Checkpoint | Streams / actual games | Wins / games | Win rate | Mean Ante | Ante≥2 | Mean steps |
|---|---:|---:|---:|---:|---:|---:|
| 0.8 Red Gold, 200M reference | 1 / 1,024 | 1 / 1,024 | 0.09765625% | 3.4678 | 92.1875% | 909.6104 |
| 0.9 Red Gold from scratch, 150M | 4 / 4,000 | 4 / 4,000 | 0.10% | 4.1450 | 92.7250% | 86.3618 |
| 0.9 Red Gold terminal, 200M | 5 / 5,000 | 41 / 5,000 | 0.82% | 4.4528 | 93.1800% | 111.6546 |
| 0.9 Plasma Gold terminal, 100M | 5 / 5,000 | 43 / 5,000 | 0.86% | 4.8396 | 98.1400% | 126.7184 |

The exact 0.8 200M reference values are **mean Ante 3.4677734375**, **Ante≥2 92.1875%**, and **mean length 909.6103515625**, with **1/1,024** wins. The earlier release illustration's 1.41 mean Ante and 29.0% Ante≥2 do not describe this checkpoint.

For Red Gold terminal, wins on evaluation seeds `1000001`, `20260707`, `7777777`, `9999999`, and `20261211` are **4, 13, 9, 7, and 8**, each out of 1,000. The **1.3%** peak is one stream, not the pooled rate. Plasma Gold terminal records **10, 6, 7, 10, and 10** wins on the same labels. The scratch reference records one win in each of the first four streams; no canonical fifth stream is present in its archived audit.

These comparisons change the engine, initial checkpoint, rewards, training budgets, and action restrictions; Plasma also changes the deck. The Red scratch experiment additionally uses a PPG auxiliary setting. They do not establish the isolated benefit of transfer or smart targeting. The 0.8 reference has only one observed win, so quoting a large multiplier from its rounded 0.1% obscures both sampling uncertainty and the different evaluation suites. Use the counts and absolute rates above.

## 5. Mutation testing: measured scope and remaining survivors

The [mutation-testing report](MUTATION_TESTING.md) describes selected Rust changes from `v0.6.0` through the 0.9 branch, tested with `cargo-mutants 27.1.0`. It is not an exhaustive audit of every engine behavior.

| Selected scope | Generated mutants after cleanup | Caught by tests | Timed out | Unviable | Survived |
|---|---:|---:|---:|---:|---:|
| Core changes in `scoring.rs`, `action_mask.rs`, `info.rs`, `state.rs`, and `step.rs` | 82 | 78 | 2 | 1 | 1, classified as equivalent in the report |
| Selected `play_best.rs` structural functions | 97 | 77 | 3 | 0 | 17 |

The earlier **80/80** core figure counts timeouts as detected and excludes the unviable mutant and the survivor classified as equivalent. It is a conditional result for that selected scope, not proof of complete game fidelity. The separate **425/425 passing Rust tests** are the recorded release test result, not an independent guarantee of correctness.

The 17 structural survivors have not all been proven behaviorally equivalent. In particular, a heuristic weight change can alter ranking or cross a later threshold. A static example in `smart_discard_best_mask` is a Steel 2 with Purple Seal, without pair or flush bonuses: `2 + 350 - 500 = -148`, while changing `+= 350` to `*= 350` produces `2 * 350 - 500 = 200`. This crosses the `keep >= 100` threshold and can change the chosen mask. This is a source-level counterexample to a blanket equivalence claim, not an executed regression test. See the detailed report for its classification and limits.

## 6. Reproduce an evaluation with pinned source and weights

### Build the released engine

Use a fresh directory, Python 3.10+, a Rust toolchain, and a suitable PyTorch installation. See [INSTALL.md](../INSTALL.md) for environment setup. The following pins the published 0.9 source; no training is started.

```bash
git clone https://github.com/Sunalamye/joker-guide.git joker-guide-v090
cd joker-guide-v090
git checkout --detach 0eafbdb2d387eb078a17e4dda8a807b111d63b54
python -m pip install maturin huggingface_hub safetensors
python -m pip install -e ./python-env
cd rust-engine/py
maturin build --release --out ../../dist/v090-wheels
cd ../..
python -m pip install --force-reinstall dist/v090-wheels/joker_core-*.whl
python -c 'import joker_core; assert joker_core.ENGINE_VERSION == "0.9.0"; print(joker_core.ENGINE_VERSION)'
```

### Download and verify the five checkpoints used below

The pinned Hub revision is `b29cf66f246d995dae158726c34365e0677635ab`. The expected hashes are recorded in the [release JSON](../results/2026-12-14_v090_release.json) and the [pinned SHA256SUMS manifest](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/SHA256SUMS). The `.pt` files include architecture and action settings; bare `.safetensors` files are not direct inputs to these evaluation scripts.

```bash
python - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

files = {
    "v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt": "282e7bd5aa291cb74ecf639651a0fa0fffc1393dc264f934afebe8b6f883c09b",
    "v090_release/v090_gold_terminal_200M/ckpt_200015872.pt": "0fe54a315ec0909ae925d6acd6e9f0d4a73881ec92fb0b8d84ce32274e4817f4",
    "v090_release/v090_plasma_gold_terminal_100M/ckpt_100007936.pt": "eefb5190960fe8a8af1b2e7b25987c13abf44429dbd4665ce9a868e3ff9def54",
    "v090_release/v090_endless_red_250M/ckpt_250019840.pt": "5d0fea9b5b86ea91ecdeb81cd8b30d054832be107196a5c3dd0acad9ffced907",
    "v090_release/v090_endless_plasma_300M/ckpt_300023808.pt": "7a8a5dd732bf07f77baed51db89810457884eccd56f0bfd57c1d78f89f2cc455"
}
for filename, expected_sha256 in files.items():
    checkpoint = hf_hub_download(
        repo_id="Soane/joker-guide-checkpoints",
        filename=filename,
        revision="b29cf66f246d995dae158726c34365e0677635ab",
        local_dir="checkpoints",
    )
    actual_sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch: {filename}")
    print(f"Verified {filename}")
PY
```

### Ordinary-mode White and Gold evaluations

These examples choose **1,000 games / 100 environments** explicitly. The archived ordinary-mode streams contain 1,000 actual games, but not every historical environment-count argument is retained. The commands specify a new evaluation setup; they do not guarantee byte-identical trajectories or scores across devices and software versions.

```bash
# Canonical White stream; archived deterministic result: 686/1,000.
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_white_smart_tarot_200M/ckpt_150011904.pt \
  --episodes 1000 --n-envs 100 --seed 20261211 \
  --deck red --stake white --deterministic

# Red Gold terminal, canonical stream; archived result: 8/1,000.
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_gold_terminal_200M/ckpt_200015872.pt \
  --episodes 1000 --n-envs 100 --seed 20261211 \
  --deck red --stake gold --deterministic

# Plasma Gold terminal, canonical stream; archived result: 10/1,000.
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast checkpoints/v090_release/v090_plasma_gold_terminal_100M/ckpt_100007936.pt \
  --episodes 1000 --n-envs 100 --seed 20261211 \
  --deck plasma --stake gold --deterministic
```

For a five-stream evaluation, repeat a given checkpoint with `1000001`, `20260707`, `7777777`, `9999999`, and `20261211`, then sum wins and actual episodes. A single command is not a five-stream mean. For the separate White stochastic evaluations, omit `--deterministic` and retain the seed and policy mode in the output record.

Both evaluation scripts restore `smart_tarot` and disabled-action settings from the checkpoint arguments. Their CLI does not require an additional `--smart-tarot` argument. Record the engine commit, checkpoint hash, deck, stake, environment count, evaluation seed, device, software versions, and action-selection mode for each new result.

### Endless evaluations

These examples explicitly use **1,024 games / 256 environments**, four games per environment, and seed `1000001`. The sample count matches the archived Endless summaries; it is not a claim that all historical invocations used exactly these arguments. `eval_endless.py` enables Endless mode itself.

```bash
# Red 250M: evaluate this checkpoint's own progression and score metrics.
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast checkpoints/v090_release/v090_endless_red_250M/ckpt_250019840.pt \
  --episodes 1024 --n-envs 256 --seed 1000001 \
  --deck red --stake white --deterministic

# Plasma 300M: its archived maximum reached was Ante 11, not 12.
PYTHONPATH=python-env/src python scripts/eval_endless.py \
  --fast checkpoints/v090_release/v090_endless_plasma_300M/ckpt_300023808.pt \
  --episodes 1024 --n-envs 256 --seed 1000001 \
  --deck plasma --stake white --deterministic
```

For additional checkpoints, use their exact versioned filename and its manifest hash. The Red `model_100M_peak_score.safetensors` artifact is distinct from the Red 250M `model.safetensors`; similarly, the Plasma 250M Ante-12 result does not belong to the Plasma 300M default weights.

## 7. Archive and historical figures

The 0.9 publication recorded **72 files** under `v090_release/`, including artifacts from eight training runs, seven `.safetensors` exports, logs, and evaluation JSONs. Its archive report recorded **45/45 LFS object hashes checked**, and the repository's `SHA256SUMS` manifest then contained **439 entries**. Those are publication-time counts with different scopes, not a claim that all repository files are LFS objects or that the current Hub file count is fixed.

The [corrected overview SVG](figures/progress_v090_hero_corrected.svg) restates the existing measurements with their actual denominators and scope; it is a caption correction, not a new evaluation. The original [hero SVG](figures/progress_v090_hero.svg), [Endless comparison image](figures/v090_endless_red_vs_plasma.png), and [Gold comparison image](figures/v090_gold_stake_comparison.png) are preserved as historical figures. Their original annotations include superseded baseline values, four-stream summaries, and overly broad claims. **Use the corrected tables and source JSONs in this guide for current numerical interpretation.** The figures have not been regenerated from new measurements.
