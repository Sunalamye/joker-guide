# Research log

This document records everything measured on this project: what changed in the engine, what was verified, how fast it runs, and every training run with its evaluation. It is meant to be a citable record for a paper, a related-work table or a baseline.

Rules for using these numbers:

- **Every number is a simulator number.** The engine was audited rule by rule against the game's 1.0.1o source ([AUDIT_FULL.md](AUDIT_FULL.md)), but no game has been replayed in the live game yet.
- **Compare only within one engine release (major.minor).** Every row of [results/index.csv](../results/index.csv) carries its engine version.
- **Evaluation is JG-Eval v1** ([EVALUATION.md](EVALUATION.md)) unless a row says otherwise: Red Deck, White Stake, 1,000 games, seed 20261211, stochastic policy, win rate with a Wilson 95% CI.
- **Negative results are kept.** A configuration that did not help is a data point too.

How to cite: see [CITATION.cff](../CITATION.cff) (GitHub shows a "Cite this repository" button). Give the engine version and the results file you use.

## 1. Timeline

| date (UTC+8) | engine | what happened | PRs |
|---|---|---|---|
| 2026-01-27 → 2026-12 | 0.1.x | original engine and reward (v3 → v10), gRPC + SB3 training | (before PRs) |
| 2026-12-11 14:15 | 0.1.x | state-machine fixes; fast in-process PyO3 training path; shared reward configs | #1 |
| 2026-12-11 14:48–15:38 | 0.1.x | MIT license, JG-Eval v1, first fidelity audit, Gymnasium env, CI; 100M-step runs on the pre-audit engine | #2, #3 |
| 2026-12-11 16:34–16:49 | 0.1.x | shop pool rarities and odds; the 10 missing jokers | #4, #5 |
| 2026-12-11 17:11–20:59 | 0.2.0-audit.1 → .8 | full rule audit, areas A–O, against the game's 1.0.1o source | #6–#27 |
| 2026-12-11 21:29 → 12-12 10:13 | 0.3.0 | invented ids removed, packs as a stage, typed shop, new actions and observation; mutation testing and state-machine audit | #28–#32 |
| 2026-12-12 12:00–12:38 | 0.3.1 | free purchases count as purchases (reward fix); first 100M run on the audited engine; release workflow | #33, #34 |
| 2026-12-12 14:40 | 0.3.1 | 50M-step network ablation, 4 configs × 3 seeds | branch `perf/deferred-value` |

## 2. Simulator fidelity

The audit lists every rule, number and effect of the game, checks each against the 1.0.1o source, and locks each fix with a test. Summary from [AUDIT_FULL.md](AUDIT_FULL.md):

| | items | share |
|---|---|---|
| already correct (OK) | 136 | 34.6% |
| WRONG | 202 | 51.4% |
| MISSING | 47 | 12.0% |
| INVENTED (not in the game) | 8 | 2.0% |
| **total** | **393** | |
| fixed / still open | 257 / 0 | |

The biggest area is the jokers (area F): 150 items, of which 86 were WRONG and 3 MISSING (59%). Before the audit the engine also had invented jokers, vouchers, tags and a deck that are not in the game, and its endless-mode scaling was wrong (scores were stored as i64; they are f64 now).

**Finding:** about two thirds of the rules in an engine that had been in use for training for months were wrong, missing or invented. Results from an unaudited simulator can be far from the real game. This is the main reason the pre-audit results in section 4 are not comparable with 0.3.

### Test strength (mutation testing)

From [MUTATION_TESTING.md](MUTATION_TESTING.md). cargo-mutants (Rust) and mutmut 2 (Python), on the code changed for 0.3 and 0.3.1:

| scope | mutants | survived, first round | survived after fixes |
|---|---|---|---|
| Rust: mask, state, consumables, shop, tags, vouchers, info, joker events | 265 | 40 | 9 (equivalent) |
| Rust: `step.rs` | 327 | 15 | 2 (equivalent) |
| Rust: observation, schema, constants, reward | 219 | 119 | 5 (equivalent; 3 refactored away) |
| Python: `obs_layout.py`, `encoder.py` | ~250 | 37 | 9 (equivalent) |
| **0.3.0 total** | **~1,061** | **211** | **25** |
| 0.3.1: Rust reward / step / shop | 37 | 4 | 0 |
| 0.3.1: Python `reward.py` (hand-made) | 9 | 4 | 2 (equivalent; caught by the golden check in CI) |

Survivors were handled by adding tests (observation spec tests, Rust↔Python reward golden), by refactoring code that let the mutant survive, or by recording them as equivalent. The state-machine audit ([STATE_MACHINE_AUDIT.md](STATE_MACHINE_AUDIT.md)) found 24 hidden-state issues (HSM-1 … HSM-24): state that changes transitions or rewards but that the agent cannot see or the mask cannot express.

## 3. Training speed

Colab T4 High-RAM (4C/8T Xeon 2.0 GHz), end-to-end env-steps per second including the PPO update, network 512-512-256, 3 epochs, batch 2048. From the README.

### Optimization ladder (pre-audit engine)

| configuration | SPS | vs SB3 |
|---|---|---|
| SB3 MaskablePPO over gRPC, 64 envs | 1,756 | 1× |
| fast_ppo + in-process PyO3 engine + Rust reward, 1024 envs | 52,325 | 29.8× |
| + CUDA Graphs + FP16 | 88,494 | 50.4× |
| + CPU/GPU double buffering | 98,532 | 56.1× |
| + compact observation + zero-copy (2048 × 128) | 128,356 | 73.1× |
| SB3-equivalent rollout size (1024 × 16) + Inductor-fused update | 148,532 | 84.6× |
| + faster best-hand evaluator | 164,029 | 93.4× |
| + CUDA-graphed GAE | 169,332 | 96.4× |
| + Inductor-fused rollout inference, compact observation written in Rust | **189,326** | **107.8×** |

### Engine 0.3.1 vs pre-audit, same machine

| | pre-audit (`30ec4a5`) | 0.3.1 |
|---|---|---|
| fast_ppo end to end | 181,299 | 128,000–132,000 |
| SB3 over gRPC | 1,195 | 731 |
| speed-up | 152× | 178× |
| Rust env alone, 1024 envs, 8 threads | 1.17M | 0.78M |
| network input width | 690 | 1,701 |

0.3 is slower because the observation is 2.5× wider and the rules do more per step.

### Does the speed cost learning?

The fast configuration was compared with SB3's geometry over many seeds (mean return, 1,000 games):

| steps | SB3 geometry, FP32 | fast config, FP16 + all optimizations | difference (95% CI) |
|---|---|---|---|
| 1M | −0.329 (6 seeds) | −0.464 (8 seeds) | −0.135 [−0.31, +0.04], p = 0.18 |
| 3M | +0.304 (9 seeds) | +0.378 (8 seeds) | +0.075 [−0.18, +0.33], p = 0.57 |

No significant difference. Very large rollouts (131k samples per iteration) learned more slowly per step, so the fast configuration keeps 16k samples per iteration like SB3. GPU training is not bit-deterministic: the same seed can differ by up to ±0.5 return.

## 4. Training runs

All rows: fast_ppo, Red Deck, White Stake, JG-Eval v1. Per-run numbers are in [results/index.csv](../results/index.csv); full records are in `results/*.json`.

### Pre-audit engine, 100M steps, seed 1

[results/2026-12-11_preaudit_100M.json](../results/2026-12-11_preaudit_100M.json). Checkpoints were lost (the Colab VM was deleted first); only the headline metrics were recorded.

| config | win rate | mean ante |
|---|---|---|
| default reward | 0.6% | 1.54 |
| minimal reward | 1.1% | 1.60 |
| default reward, low entropy (0.01 → 0.001) | 1.9% | 1.85 |

### Engine 0.3.1, 100M steps, seed 0

[results/2026-12-12_v031_red_white_s0.json](../results/2026-12-12_v031_red_white_s0.json). Checkpoint and logs saved with checksums.

| win rate (95% CI) | mean ante | ante ≥ 2 | ante ≥ 3 | SPS |
|---|---|---|---|---|
| 0.1% (0.02–0.56%) | 1.742 | 32.3% | 21.1% | 127,128 |

### Engine 0.3.1, 50M-step network ablation, 3 seeds each

[results/2026-12-12_ablation_50M.json](../results/2026-12-12_ablation_50M.json). Mean ± sample standard deviation over seeds 0, 1 and 2. No run won a game.

| config | change | SPS | mean ante | ante ≥ 2 |
|---|---|---|---|---|
| base | batch 2048 | 121,135 | 1.190 ± 0.054 | 9.4% |
| shared | policy and value share the trunk | **155,945 (+28.7%)** | 1.203 ± 0.027 | 9.0% |
| bs4096 | batch 4096 | 138,303 (+14.2%) | 1.171 ± 0.005 | 7.7% |
| relheads | loss only on the action heads that the chosen action type uses | 123,065 | 1.316 ± 0.229 | 14.4% |

## 5. Findings so far

1. **The audited game is much harder for the agent.** Same trainer and budget: the pre-audit engine reached up to 1.9% wins; 0.3.1 reached 0.1%. The trainer did not change. The engine did: its rules (section 2), and also its observation and actions, so this comparison cannot tell how much each part contributed.
2. **Most games are lost in ante 1.** The agent does not reliably pick a strong 5 out of 8 cards. Card selection is 8 (now 12) independent binary heads, and this is the main suspected bottleneck.
3. **Lower entropy helped more than reward shaping** on the pre-audit engine (one seed each, so a lead, not a result).
4. **A shared trunk is free speed:** +28.7% SPS with the same learning at 50M steps.
5. **A larger batch (4096) does not help:** +14% SPS, slightly lower mean ante.
6. **relheads is undecided:** one seed was the best run of the ablation (1.58), the other two were ordinary. 3 seeds are not enough to tell. This is why every comparison uses at least 3 seeds.
7. **Tried and not kept** (slower or no change end to end): values computed after the rollout instead of during it (about 5% slower on T4); one GEMM for the first layers of policy and value; `--epoch-graph`.
8. **50M steps is early:** the seed-0 baseline was at mean ante 1.74 after 100M. The next round runs 100M.

## 6. Artifacts

| results file | checkpoints and logs |
|---|---|
| `2026-12-11_preaudit_100M.json` | lost |
| `2026-12-12_v031_red_white_s0.json` | saved (sha256 in the file); held by the owner, not yet public |
| `2026-12-12_ablation_50M.json` | saved (sha256 in the file); held by the owner, not yet public |

For others to use these runs as data points, the checkpoints should be published, for example on the Hugging Face Hub or as a GitHub release archived on Zenodo (which gives a DOI).

## 7. Adding a record

Every experiment, including failed ones:

1. Write `results/<date>_<name>.json` in one of the two shapes that [scripts/build_results_index.py](../scripts/build_results_index.py) reads: a single run (`run`, `setup`, `eval`, `artifacts`) or an experiment (`experiment`, `common`, `configs`, `seeds`, `runs`, `artifacts`, `reading`).
2. Include the engine version, the git commit, the full command, the hardware, the JG-Eval metrics and the checksums of the saved checkpoint and logs.
3. Run `python scripts/build_results_index.py`. CI fails if `results/index.csv` is out of date.
4. Add a line to the timeline and a table to section 4 here, and any new finding to section 5.
5. Copy checkpoints and logs off the training machine **before** deleting it.

## 8. How the work was done

The engine audit, the speed work and the experiments were carried out with AI coding agents (Claude, in two parallel sessions), directed and reviewed by the repository owner. Every change went through a pull request with CI. Rules were checked against the game's own source, read locally and never committed.
