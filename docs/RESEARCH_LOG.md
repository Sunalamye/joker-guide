# Research log

This document records everything measured on this project: what changed in the engine, what was verified, how fast it runs, and every training run with its evaluation. It is meant to be a citable record for a paper, a related-work table or a baseline.

Rules for using these numbers:

- **Every number is a simulator number.** The engine was audited rule by rule against the game's 1.0.1o source ([AUDIT_FULL.md](AUDIT_FULL.md)), but no game has been replayed in the live game yet.
- **Compare only within one engine release (major.minor).** Every row of [results/index.csv](../results/index.csv) carries its engine version.
- **Evaluation is JG-Eval v1** ([EVALUATION.md](EVALUATION.md)) unless a row says otherwise: Red Deck, White Stake, 1,000 games, seed 20261211, stochastic policy, win rate with a Wilson 95% CI.
- **Negative results are kept.** A configuration that did not help is a data point too.

The detailed write-up of the 2026-12-12 speed and ablation experiments (in Chinese, with the profiler breakdown, every optimization tried and the list of untested methods with references) is [EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md). This log is the index across all dates.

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
| 2026-12-12 14:40 | 0.3.1 | 50M-step network ablation, 4 configs × 3 seeds | #36 |
| 2026-12-12 15:48 | 0.3.1 | 100M-step ablation (shared trunk + relevant heads vs base, 3 seeds, evaluated every 25M); per-blind hazard rates | #36 |
| 2026-12-12 16:30 | 0.3.1 | checkpoints and logs published on the Hugging Face Hub | #39 |
| 2026-12-12 16:16–16:58 | 0.3.1 | entropy retune: 0.01 → 0.001, 3 seeds × 100M, evaluated every 25M | #40 |
| 2026-12-12 17:10–17:58 | 0.4.0 | per-card hand helper features in the observation; 3 seeds × 100M, evaluated every 25M | #41 |
| 2026-12-12 17:53–18:07 | 0.3.1 | training speed on Colab L4 and A100 (H100 and G4 not available) | #42 |
| 2026-12-12 18:28–19:07 | 0.4.0 | engine 0.4 on T4 and L4, standard and 2048-env configurations trained to 100M and evaluated; 2048 envs, 3 seeds on L4 | #43 |
| 2026-12-12 19:02–19:24 | 0.4.0 | lossless speed options on T4 (alignment, static-feature cache, pinned uploads) | #43 |
| 2026-12-12 19:26–20:36 | 0.4.0 | 1B-step run, 2048 envs, evaluated every 100M | #45 |
| 2026-12-12 19:49–20:14 | 0.4.0 | minimal reward (sparse progress only), stopped after seed 0 | #45 |
| 2026-12-12 20:05–20:56 | 0.5.0 | boss hand rules in the observation; 3 seeds × 100M; per-boss hazard in `diagnose_losses.py` | #44, #45 |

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

### Engine 0.3.1 on other Colab GPUs

[results/2026-12-12_gpu_speed.json](../results/2026-12-12_gpu_speed.json). Same code (`31fc29e`), 12M-step runs, end-to-end SPS. *Standard* is the configuration of every training run in section 4 (1024 envs × 16 steps, batch 2048); *big* doubles the envs and the batch, which halves the gradient steps per env step and has not been validated for learning. The CPU comes with the GPU on Colab and cannot be chosen.

| GPU | host CPU | Rust env alone (1024 envs) | standard | rollout / update per iteration | big | 100M steps, standard |
|---|---|---|---|---|---|---|
| T4 (High-RAM) | 4 cores / 8 threads, 2.0 GHz | 0.78M | 128k–132k (1×) | 40–42 / 82–87 ms | — | ~13 min |
| L4 | 12 vCPU, 2.2 GHz | 1.06M | 211k (1.65×) | 32.9 / 44.6 ms | 288k (2.25×) | ~8 min |
| A100 40 GB | 12 vCPU, 2.2 GHz | 1.13M | 256k (2.0×) | 31.5 / 31.9 ms | 359k (2.8×) | ~6.5 min |

The faster GPUs are busy only 57–59% of the time with the standard configuration. On the A100 the rollout (16 environment steps with policy inference, overlapped with the Rust env) takes as long as the PPO update, so more GPU alone stops helping; a bigger batch of environments fills it. H100 and G4 were listed but could not be assigned (no capacity at the time). Both runs together cost about 3.7 Colab compute units.

### Engine 0.4.0 on T4 and L4, trained to 100M and evaluated

[results/2026-12-12_v040_gpu.json](../results/2026-12-12_v040_gpu.json). Main at `564f316`, seed 0 unless noted, each run trained to 100M steps and evaluated with JG-Eval v1. *Standard* is 1024 envs, batch 2048 (every run in section 4); *2048 envs* is 2048 envs, batch 4096 (32,768 samples and 24 updates per iteration, so half the gradient steps per env step). A100, H100 and G4 could not be assigned this time.

| GPU | configuration | SPS | minutes to 100M (incl. compile) | GPU busy / SM clock | mean ante | wins / 1,000 |
|---|---|---|---|---|---|---|
| T4 | standard | 126,702 | 15.5 | 73% / 1,275 MHz | 3.938 | 7 |
| T4 | 2048 envs | 146,755 (+16%) | 13.7 | 76% / 1,035 MHz | 4.290 | 19 |
| L4 | standard | 209,360 (1.65×) | 11.2 | 62% / 1,935 MHz | 4.040 | 6 |
| L4 | 2048 envs, 3 seeds | 268,433–269,152 (2.12×) | 8.9 | 62% / 1,830 MHz | **4.267** (4.067–4.373) | 14–21 |

- The same configuration learns the same on both cards (3.94 and 4.04, within the seed spread of 3.96–3.99 from section 4); only the time differs.
- The 2048-env configuration is faster **and** learns more on engine 0.4. Its entropy stays higher (2.22–2.26 at 100M against 2.14) and it stops early on KL less often. This reverses the 0.3.1 result at 50M (finding 5), which changed only the batch size.
- The Rust env alone is slower in 0.4 (T4 573k, L4 817k env-steps/s at 1024 envs, against 780k and 1.06M for 0.3.1) because of the hand features, but end to end this is hidden: on T4 the GPU is the limit, and under load it is power-capped at 1,035–1,275 MHz.

### Lossless speed options on T4 (engine 0.4.0)

[results/2026-12-12_phase_a_speed.json](../results/2026-12-12_phase_a_speed.json). Standard configuration, 12M steps per run. Correctness was checked directly on the GPU with 4,096 engine observations: the cached features give bitwise identical outputs and gradients; alignment changes values by at most one FP16 ulp.

| option | what it does | SPS (runs) |
|---|---|---|
| none | | 122,522 / 124,047 / 124,472 (mean 123,680) |
| `--align-dims 64` | encoder output 1737 → 1792 with zero features, action head 391 → 392 rows (Tensor Core shapes) | 125,891 |
| `--pinned-rollout` | reward / done uploaded through pinned rows without blocking | 124,883 |
| both | | 125,112 / 126,132 (+1.5%) |
| static-feature cache | dense + one-hot computed once per iteration instead of per minibatch | 121,182 (slower; removed) |

The predicted +10–20% did not appear. Inductor already fuses the one-hot work, and the T4 is power-limited. Alignment and pinned uploads are kept as opt-in flags (+1.5%, about the run-to-run spread).

### Does the speed cost learning?

The fast configuration was compared with SB3's geometry over many seeds (mean return, 1,000 games):

| steps | SB3 geometry, FP32 | fast config, FP16 + all optimizations | difference (95% CI) |
|---|---|---|---|
| 1M | −0.329 (6 seeds) | −0.464 (8 seeds) | −0.135 [−0.31, +0.04], p = 0.18 |
| 3M | +0.304 (9 seeds) | +0.378 (8 seeds) | +0.075 [−0.18, +0.33], p = 0.57 |

No significant difference. Very large rollouts (131k samples per iteration) learned more slowly per step, so the fast configuration keeps 16k samples per iteration like SB3. GPU training is not bit-deterministic: the same seed can differ by up to ±0.5 return.

## 4. Training runs

All rows: fast_ppo, Red Deck, White Stake, JG-Eval v1. Per-run numbers are in [results/index.csv](../results/index.csv); full records are in `results/*.json`.

![Mean ante and win rate by training steps across engine releases](figures/progress_mean_ante_win_rate.png)

Overview: engine 0.3.1 → 0.4.0 (hand features) → 0.5.0 (boss rules), and the 1B-step run on 0.4.0. Drawn by `scripts/plot_curves.py` from the results files named under the figure.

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

This round ran on a commit that computed values after the rollout, about 5% slower than main for every config.

![Mean ante during training, 50M-step ablation](figures/ablation_50M_mean_ante.png)

### Engine 0.3.1, 100M-step ablation, evaluated every 25M steps

[results/2026-12-12_ablation_100M.json](../results/2026-12-12_ablation_100M.json). The two options that looked best at 50M, combined, against the base. Mean ante over seeds; training time excludes compilation. Base seed 0 is the 100M run above (only its 100M checkpoint was kept), so base has 2 seeds before 100M.

| config | SPS | 25M | 50M | 75M | 100M | minutes to 100M |
|---|---|---|---|---|---|---|
| base | 129,806 | 1.065 | 1.126 | 1.312 | **1.728** (1.633–1.809) | 12.9 |
| shared trunk + relevant heads | **169,324 (+30%)** | 1.060 | 1.118 | 1.170 | 1.289 (1.264–1.302) | 9.8 |

By wall clock the two tie only at about 10 minutes (shared 1.29 at 9.8 min, base 1.31 at 9.6 min); after that the base leads.

![Mean ante by steps and by training time, 100M-step ablation](figures/ablation_100M_mean_ante.png)

### Engine 0.3.1, entropy retune, 100M steps, 3 seeds

[results/2026-12-12_entropy_100M.json](../results/2026-12-12_entropy_100M.json). Same flags as the base of the 100M ablation, only `--ent-coef 0.01 --ent-final 0.001` (default 0.06 → 0.025); main at `952fa10`. Mean ante over seeds; base row copied from the table above.

| config | SPS | 25M | 50M | 75M | 100M | minutes to 100M |
|---|---|---|---|---|---|---|
| base (0.06 → 0.025) | 129,806 | 1.065 | 1.126 | 1.312 | **1.728** (1.633–1.809) | 12.9 |
| low entropy (0.01 → 0.001) | 144,388 | **1.294** | **1.432** | **1.524** | 1.580 (1.498–1.657) | 11.5 |

No run won a JG-Eval game at 100M (one game at 75M on seed 0). Why the curve flattens: the policy entropy falls to about 0.5 (base about 1.9 at 100M), and the KL early stop (`target_kl` 0.02) ends about 95% of the updates in the second half of training (base about 8%). Cutting the update short is also why SPS is higher. At 100M the low-entropy agents lose 55–66% of games at the first small blind (base seed 0: 34%), yet the games that pass ante 1 go further than the base's: their mean final ante is 3.6–3.7, against 3.2 for base seed 0.

### Engine 0.4.0: hand helper features, 100M steps, 3 seeds

[results/2026-12-12_v040_hand_100M.json](../results/2026-12-12_v040_hand_100M.json). Engine 0.4 adds three numbers to each hand card (`handN.aux`): how many visible cards share its rank, how many share its suit (by flush rules), and whether it scores in the best hand of the visible cards. Rules, rewards and trainer flags are unchanged; the base row is engine 0.3.1 from the table above.

| engine | SPS | 25M | 50M | 75M | 100M | ante ≥ 2 at 100M | wins / 1,000 at 100M | minutes to 100M |
|---|---|---|---|---|---|---|---|---|
| 0.3.1 base | 129,806 | 1.065 | 1.126 | 1.312 | 1.728 (1.633–1.809) | 32.3% (seed 0) | 1 / 1 / 0 | 12.9 |
| 0.4.0 hand features | 126,885 (−2.2%) | **2.606** | **3.159** | **3.689** | **3.976** (3.958–3.989) | **87.0%** | **9 / 9 / 10** | 13.1 |

Seeds agree closely (100M range 0.03 ante). The 0.4 agent at 25M is already better than the 0.3.1 agent at 100M.

Hazard at 100M (mean of the 3 seeds; games lost at this blind / games that reached it):

| blind | small | big | boss |
|---|---|---|---|
| ante 1 | 1.7% (0.3.1: 34%) | 4.8% (33%) | 7.0% (23%) |
| ante 2 | 1.9% | 3.0% | 8.9% |
| ante 3 | 1.0% | 3.0% | 11.4% |
| ante 4 | 3.9% | 6.7% | 24.8% |
| ante 5 | 7.9% | 19.7% | 45.9% |
| ante 6 | 6.9% | 22.7% | 39.8% |
| ante 7 | 4.8% | 22.2% | 49.5% |
| ante 8 | 5.0% | 6.4% | 61.5% |

The losses moved from the first blind to the boss blinds and the big blinds from ante 5 on, where the score target outgrows what the agent builds with jokers.

### Engine 0.4.0, 1B steps (2048 envs), evaluated every 100M

[results/2026-12-12_v040_big_1B.json](../results/2026-12-12_v040_big_1B.json). One seed on a Colab L4, 265k SPS, 63 minutes of training. The entropy schedule (0.06 → 0.025) runs over the whole 1B steps, so the early points are not the same as a 100M run's.

| steps | 100M | 200M | 300M | 400M | 500M | 600M | 700M | 800M | 900M | 1B |
|---|---|---|---|---|---|---|---|---|---|---|
| mean ante | 3.07 | 3.71 | 3.91 | 4.27 | 4.35 | 4.62 | 4.62 | 4.87 | 4.92 | **5.01** |
| wins / 1,000 | 7 | 11 | 21 | 22 | 35 | 43 | 42 | 55 | 49 | **58** (95% CI 45–74) |

Boss hazard at 1B: ante 4 12%, ante 5 25%, ante 6 31%, ante 7 43%, ante 8 43% (the standard 100M runs in the next-to-last table: 25%, 46%, 40%, 50%, 62%). Late losses still hold about $49 and 5 jokers.

### Engine 0.5.0: boss hand rules in the observation, 3 seeds × 100M

[results/2026-12-12_v050_boss_100M.json](../results/2026-12-12_v050_boss_100M.json). The Eye (no repeated hand type), The Mouth (only the first hand type) and The Ox (the most played hand sets money to 0) depend on what has been played, which the 0.4 observation did not show. 0.5 adds `boss_block` (12 hand types, blocked now or not) and `ox_hand`. Same 2048-env configuration; 0.4 comparison from the L4 runs above; per-boss hazard from `diagnose_losses.py`, 1,000 games per seed.

| engine | mean ante at 100M | wins / 1,000 | The Mouth hazard | The Eye hazard |
|---|---|---|---|---|
| 0.4.0 | 4.373 / 4.067 / 4.362 | 16 / 14 / 21 | 51.7% / 50.9% / 48.3% | 30.0% / 35.2% / 30.7% |
| 0.5.0 | 4.214 / 4.247 / 4.187 | 13 / 20 / 20 | 40.5% / 36.2% / 31.8% | 30.9% / 23.9% / 28.0% |

The targeted deaths fall (The Mouth by 14 points), but these bosses are only about 7% of boss encounters, so mean ante does not move.

### Minimal reward on engine 0.4.0

[results/2026-12-12_reward_minimal_v040.json](../results/2026-12-12_reward_minimal_v040.json). With only terminal, blind-clear and ante-progress reward (shop, money and other shaping off), seed 0 reaches mean ante 1.047 at 100M (entropy rises to 5.76); stopped after one seed. On the pre-audit engine this config had been better than the default (finding 3); on 0.4 the shaping is needed.

### Method screening on engine 0.5.0, 100M steps

[results/2026-12-12_methods_screening_v050.json](../results/2026-12-12_methods_screening_v050.json). The training methods suggested in the 2026-12 analyses, each switched on alone in the 2048-env configuration of 0.5 (512-512-256 tanh), seed 0, evaluated every 25M. The three that beat the reference got two more seeds. Reference on the same engine: base 4.264 (this round, T4) and 4.214 / 4.247 / 4.187 (3 seeds, `v050_boss_100M`). The L4 runs are about twice as fast as the T4 runs, so SPS compares only within one GPU (L4 reference: 266k).

| method | change | mean ante at 100M | wins / 1,000 | SPS |
|---|---|---|---|---|
| base (T4) | none | 4.264 | 17 | 138k (T4) |
| **net256** | 256-256-256 instead of 512-512-256 | **4.620 / 4.581 / 4.662** | 35 / 22 / 24 | 309k (L4, +16%) |
| **silu** | SiLU instead of tanh | **4.653 / 4.590 / 4.628** | 30 / 35 / 32 | 142k (T4) |
| hlgauss | HL-Gauss classification value head | 4.419 / 4.304 / 4.423 | 20 / 15 / 15 | 137k (T4) |
| qmc | quasi-Monte Carlo (Sobol) action noise | 4.377 / 4.173 / 4.333 | 22 / 11 / 18 | 266k (L4) |
| ppg | Phasic Policy Gradient aux value epoch | 4.336 | 14 | 205k (L4) |
| archive | Go-Explore restarts from ante ≥ 3 blinds (p 0.5) | 4.274 | 32 | 258k (L4) |
| plr | Prioritized Level Replay over seeds | 4.260 | 19 | 266k (L4) |
| cem | elite cloning (top 10% returns) | 4.242 | 33 | 251k (L4) |
| levels | archive, ante buckets picked uniformly | 4.241 | 26 | 258k (L4) |
| diverse | minibatches spread by a random projection (DPP stand-in) | 4.239 | 16 | 265k (L4) |
| stratify | minibatches stratified by stage (as run: grouping bug, partly stratified) | 4.221 | 20 | 265k (L4) |
| popart | PopArt value normalisation | 4.208 | 21 | 139k (T4) |
| crn | common random numbers (each seed twice) | 4.185 | 23 | 266k (L4) |
| relu | ReLU instead of tanh | 4.183 | 24 | 143k (T4) |
| huber | Huber value loss | 4.177 | 22 | 140k (T4) |
| ess | ESS early stop instead of KL | 4.156 | 15 | 270k (L4) |
| epochs2 | 2 epochs | 4.099 | 15 | 181k (T4) |
| quantile | reward scaled by a quantile of \|return\| | 4.081 | 11 | 138k (T4) |
| symlog | value in symlog space | 4.010 | 8 | 140k (T4) |
| sil | Self-Imitation Learning (coef 0.1) | 3.979 | 9 | 235k (L4) |
| epochs4 | 4 epochs | 3.781 | 12 | 228k (L4) |
| issub | keep 50% of samples by \|advantage\| | 3.120 | 1 | 367k (L4) |

Only the network changes beat the reference on all three seeds: a smaller network and SiLU. Most of the sampling and estimator methods land within about 0.1 of the base. Importance subsampling, 4 epochs, SIL and a symlog value hurt.

### Methods suggested but not run

- **tiny-cuda-nn fully fused MLPs**: these support widths up to 128 neurons, and the network here is 256–512 wide. The 128-wide two-layer network on engine 0.6 (below) is the first configuration it could apply to. Not tried yet.
- **APPO / IMPALA with V-trace**: V-trace corrects for actors that lag behind the learner. Here the rollout and the update are synchronous on one GPU (the double buffer only overlaps the two env halves), so the importance ratios are 1 and V-trace reduces to the GAE already used.
- **Doubly robust off-policy evaluation**: JG-Eval plays 1,000 real games in about 15 seconds on the GPU, so there is no logged data to reuse and no need to estimate a policy's value off-policy.

### What the 1B agent does

[results/2026-12-12_behavior_1B.json](../results/2026-12-12_behavior_1B.json), [BEHAVIOR_1B.md](BEHAVIOR_1B.md), from [scripts/behavior_report.py](../scripts/behavior_report.py) on the 1B-step 0.4.0 checkpoint (1,000 games on the CPU): 45 wins, mean ante 4.97. In won games 43% of the hands played are High Card and 39% Pair. The jokers bought most add flat mult or chips (Banner, Abstract, Blue, Green, Misprint, Swashbuckler). Won games end with $150 on average. Mercury (Pair) is the planet used most, and Hieroglyph the voucher bought most.

### Where the 0.3.1 agent loses

[results/2026-12-12_v031_hazard_by_blind.json](../results/2026-12-12_v031_hazard_by_blind.json): the 100M seed-0 checkpoint, 1,000 games. Hazard = games lost at this blind / games that reached it.

| blind | reached | hazard |
|---|---|---|
| ante 1 small / big / boss | 1000 / 661 / 443 | 34% / 33% / 23% |
| ante 2 small / big / boss | 341 / 314 / 286 | 8% / 9% / 19% |
| ante 3 small / big / boss | 233 / 218 / 202 | 6% / 7% / 25% |
| ante 4 small / big / boss | 152 / 138 / 112 | 9% / 19% / 41% |
| ante 5 small / big / boss | 66 / 59 / 34 | 11% / 42% / 65% |

![Hazard rate by blind](figures/hazard_by_blind.png)

659 of 1,000 games end in ante 1, on average with 68% of the target score, no plays left and 0.65 jokers held. The first small blind (300 chips, before any shop) already ends 34% of games.

### Training curves

[results/curves/2026-12-12_ablation_curves.csv](../results/curves/2026-12-12_ablation_curves.csv) holds the TensorBoard scalars of every run above (and of the four 12M-step speed A/B runs), sampled every 1M steps, in long format (`experiment, config, seed, step, wall_seconds, metric, value`). Metrics: mean ante and win rate of games finished during training, episode return, entropy and its coefficient, value and policy loss, approx KL, clip fraction, SPS. Base seed 0 of the 100M round is the earlier run, whose log is not in these archives.

They were extracted from `exp_round1_logs.tgz` and `exp_round2_logs.tgz`, whose sha256 match the results files. All 32 JG-Eval files in those archives were checked against the results files: no difference. The figures are drawn by [scripts/plot_curves.py](../scripts/plot_curves.py).

## 5. Findings so far

1. **The audited game is much harder for the agent.** Same trainer and budget: the pre-audit engine reached up to 1.9% wins; 0.3.1 reached 0.1%. The trainer did not change. The engine did: its rules (section 2), and also its observation and actions, so this comparison cannot tell how much each part contributed.
2. **Most games were lost in ante 1, by not scoring enough, because the observation did not say which cards form the best hand.** On 0.3.1, 34% die at the first small blind. Engine 0.4 adds that information per card (same-rank count, same-suit count, in the best hand) and nothing else: mean ante at 100M goes from 1.73 to 3.98, wins from about 1 to 9–10 per 1,000, and deaths at the first small blind from 34% to under 2% (3 seeds each). This is by far the largest gain in this log. The bottleneck is now the boss blinds from ante 4 on.
3. **Lower entropy helped more than reward shaping** on the pre-audit engine (one seed each, so a lead, not a result).
4. **Faster is not better.** Shared trunk + relevant heads is 30% faster, but at 100M steps it reaches mean ante 1.29 against 1.73 for the base, and it ties the base by wall clock only around 10 minutes. At 50M the shared trunk alone looked like free speed (+28.7% SPS, same learning); that reading was wrong. The two options have not been tested separately at 100M.
5. **Batch size alone (4096) did not help on 0.3.1 at 50M** (+14% SPS, slightly lower mean ante). **Doubling the envs with it does help on 0.4:** 2048 envs with batch 4096 is 16–28% faster and reaches mean ante 4.27 at 100M (3 seeds on L4) against 3.96–3.99, so it is the configuration to use for longer runs.
6. **Short comparisons mislead.** On engine 0.3.1 the learning curves separate only after 50M steps: every config was within noise at 50M (relheads had one lucky seed). Compare at 100M steps or more, at least 3 seeds, by time to reach a target.
7. **Tried and not kept** (slower or no change end to end): values computed after the rollout instead of during it (about 5% slower on T4); one GEMM for the first layers of policy and value; `--epoch-graph`.
8. **One T4 is at its limit.** Lossless options (alignment to Tensor Core shapes, pinned uploads, a static-feature cache) added at most 1.5% on engine 0.4. Six optimizations that do not change the math gave no end-to-end gain; under full load the GPU runs at about 1,125 MHz (thermal and power limited). More speed now needs a smaller input (for example Deep Sets over the shop and pack slots) or a faster GPU.
9. **On 0.3.1, low entropy (0.01 → 0.001) learns fastest early and then stalls.** It leads the base up to 75M (1.52 vs 1.31) and trails at 100M (1.58 vs 1.73, 3 seeds each). The entropy collapses and the KL early stop cuts almost every later update. So finding 3 does not carry over to the audited engine as is; a schedule that ends higher than 0.001, or a larger `target_kl` late in training, are the next things to test. The default stays 0.06 → 0.025.
10. **Longer training is the cheapest gain now.** The 2048-env run goes from mean ante 3.07 at 100M to 5.01 at 1B (wins 0.7% → 5.8%) and has not flattened (one seed).
11. **Showing rule-relevant state helps the targeted situation but not always the average.** Engine 0.5 shows the boss hand rules: The Mouth deaths drop from 50% to 36%, mean ante is unchanged at 100M. Engine 0.4's hand features changed the most common decision and doubled mean ante.
12. **The agent dies rich.** Late losses hold $49–65 (interest stops at $25) and almost full joker slots, so the next gap is spending: replacing jokers, rerolling and buying. Removing all shaping (minimal reward) does not learn at 100M.

## 6. Artifacts

| results file | checkpoints and logs |
|---|---|
| `2026-12-11_preaudit_100M.json` | lost |
| `2026-12-12_v031_red_white_s0.json` | public: `v031_red_white_s0/`, `logs/v031_red_white_s0_logs.tgz` |
| `2026-12-12_ablation_50M.json` | public: `ablation_50M/`, `logs/ablation_50M_logs.tgz` |
| `2026-12-12_ablation_100M.json` | public: `ablation_100M/`, `logs/ablation_100M_logs.tgz` |
| `2026-12-12_entropy_100M.json` | public: `entropy_100M/`, `logs/entropy_100M_logs.tgz` |
| `2026-12-12_v040_hand_100M.json` | public: `v040_hand_100M/`, `logs/v040_hand_100M_logs.tgz` |
| `2026-12-12_gpu_speed.json` | none: speed only, the runtimes were deleted after reading the trainer's final log lines |
| `2026-12-12_v040_gpu.json` | public: `gpu_v040/t4/`, `gpu_v040/l4/`, `logs/gpu_v040_*.tgz` |
| `2026-12-12_v040_big_1B.json` | public: `v040_big_1B/`, `logs/v040_big_1B_logs.tgz` |
| `2026-12-12_reward_minimal_v040.json` | public: `reward_minimal_v040/`, `logs/reward_minimal_v040_logs.tgz` |
| `2026-12-12_v050_boss_100M.json` | public: `v050_boss_100M/`, `logs/v050_boss_100M_logs.tgz` |
| `2026-12-12_phase_a_speed.json` | public: `logs/phase_a_t4_logs.tgz` (12M-step speed runs, checkpoints not kept) |

The log archives (training logs, TensorBoard events, every eval JSON) are 8.4 MB and 6.4 MB; the curves CSV in `results/curves/` carries what the figures need.

The checkpoints and log archives are public on the Hugging Face Hub at [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints) (paths above are relative to that repo). Its `SHA256SUMS` lists the hash of every file there (the results files list the hashes of the archives the files came from). A DOI would still need an archive such as Zenodo.

## 7. Adding a record

Every experiment, including failed ones:

1. Write `results/<date>_<name>.json` in one of the shapes that [scripts/build_results_index.py](../scripts/build_results_index.py) reads: a single run (`run`, `setup`, `eval`, `artifacts`), an experiment (`experiment`, `common`, `configs`, `seeds`, `runs`, `artifacts`, `reading`), or an experiment with learning curves (the same plus `points`: one entry per config, seed and evaluation step). Diagnostics (hazard tables and the like) can sit next to them; the index skips them.
2. Include the engine version, the git commit, the full command, the hardware, the JG-Eval metrics and the checksums of the saved checkpoint and logs.
3. Run `python scripts/build_results_index.py`. CI fails if `results/index.csv` is out of date.
4. Add a line to the timeline and a table to section 4 here, and any new finding to section 5.
5. Copy checkpoints and logs off the training machine **before** deleting it.

## 8. How the work was done

The engine audit, the speed work and the experiments were carried out with AI coding agents (Claude, in two parallel sessions), directed and reviewed by the repository owner. Every change went through a pull request with CI. Rules were checked against the game's own source, read locally and never committed.


## 2026-12-13 — Engine 0.6 Colab recovery

- [Raw recovery record](../results/2026-12-13_colab_recovery.json): 51 runs, original evaluation JSON, flags, wall time and locally measured artifact hashes. L4 and T4 checkouts differ; keep their provenance distinct. Archive hashes are not proof that the full archive has been uploaded.
- [SiLU 256x2 1B learning curve](../results/2026-12-13_v060_silu_2x256_1B.json): 1,000,013,824 steps; 197/1,000 wins, mean ante 6.069; single training seed. Historical recorded evaluations, not a rerun or a controlled cross-engine comparison.
- [Verified Hub recovery](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/recovery/v060_silu_2x256_1B): inference state dict and final optimizer checkpoint reconstructed and compared to the source; all fragments verified after download. The final checkpoint SHA-256 is `79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed`.
- Full intermediate checkpoint/log archives remain on Colab. PR #48 review and final release remain pending. Legacy 0.4 Hub default retained for compatibility.
