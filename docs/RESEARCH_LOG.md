# Research log

This document records published measurements and their historical context: engine changes, verification, throughput, and training/evaluation runs. The current published release is Engine **0.9.0**. Its ordinary-mode evaluation streams contain 1,000 games; the 0.7/0.8 release streams contain 1,024. Use the versioned raw results and each run's actual setup for a citable baseline.

Rules for using these numbers:

- **Every number is a simulator number.** The engine was audited rule by rule against the game's 1.0.1o source ([AUDIT_FULL.md](AUDIT_FULL.md)), but no game has been replayed in the live game yet.
- **Compare only within one engine release (major.minor).** Every row of [results/index.csv](../results/index.csv) carries its engine version.
- **Record the actual evaluation setup** ([EVALUATION.md](EVALUATION.md)): the original JG-Eval v1 baseline uses Red Deck / White Stake, 1,000 games, seed 20261211 and stochastic actions. Published 0.7/0.8 release runs use 1,024 games per evaluation stream and usually deterministic actions. The raw `episodes` field takes precedence over a historical "1,000-game" caption; four release streams total 4,096 games. These are evaluation seeds, not four independent training runs.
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
| 2026-12-12 21:30 → 12-13 00:35 | 0.5.0 | method screening: 31 runs × 100M across 22 RL/architecture methods (L4 & T4); only smaller network (`256×3`) and `SiLU` beat base on all 3 seeds | #48 |
| 2026-12-13 00:00–03:30 | 0.6.0 | `PLAY_BEST` macro, `power` & `jokerN.value` obs, reward configs (`shop_fix`, `pbrs`, `minimal`), Deep Sets, Go-Explore archive restarts; 18 screening runs × 100M + two 1B runs (`silu_1B`: 16.3% / 5.72; `silu_2x256_1B`: **19.7% / 6.069**) | #48 |
| 2026-12-13 17:11–17:39 | 0.6.0 | PR #48 merged into `main`; verified recovery scripts & fragments published on Hub; 0.6.0 release & reproduction guide and 1B behavior/hazard analysis | #48 |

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

[results/2026-12-12_reward_minimal_v040.json](../results/2026-12-12_reward_minimal_v040.json). With only terminal, blind-clear and ante-progress reward (shop, money and other shaping off), seed 0 reaches mean ante 1.047 at 100M (entropy rises to 5.76); stopped after one seed. On the pre-audit engine this config had been better than the default (finding 3); the recorded 0.4 run did not reproduce that benefit. This single run does not establish that shaping is necessary under every training setup.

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
- **Doubly robust off-policy evaluation**: JG-Eval plays 1,000 simulated games in about 15 seconds on the GPU, so there is no logged data to reuse and no need to estimate a policy's value off-policy.

### Engine 0.6.0: 100M screening (18 runs) and two 1B-step runs

[results/2026-12-13_v060_100M.json](../results/2026-12-13_v060_100M.json), [results/2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json), [results/2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json), and [results/2026-12-13_colab_recovery.json](../results/2026-12-13_colab_recovery.json). Full tables, flags, commit provenance (L4 `687f4976` vs T4 `cc776b91`), and reproduction commands are in [RELEASE_0.6.0.md](RELEASE_0.6.0.md).

![Engine 0.6.0 100M screening results](figures/v060_100M_mean_ante.png)

Summary of the 100M screening (JG-Eval v1, 1,000 games; 256×3 tanh unless noted):

- **Top architectures:** `ds_silu_net2x256` **5.249 / 7.9%**, `fix_deepsets` **5.201 / 6.8%**, `deepsets` **5.169 / 7.7%**, `silu_net2x256` **5.130 / 7.9%**, `silu` **5.000 / 4.7%**, `net2x256` **4.911 / 5.0%**, `net2x128` **4.877 / 4.1%** — vs `v060_base` **4.568 / 3.9%**.
- **Sparse reward + archive restarts (`minimal_arch30`):** **4.580 / 2.9%** (seed 0) and **4.644 / 4.5%** (seed 1), close to the shaped-reward baseline's mean Ante 4.568. The earlier 1.047 result used Engine 0.4 without archive restarts, so this is not an archive-only comparison.
- **No gain / worse:** `nomacro` 4.669 / 2.3% (slower early learning, lower wins), `fix` 4.489 / 3.0%, `fix_levels30` 4.462 / 3.1%, `fix_arch30` 4.324 / 2.1%, `fix_sil` 4.195 / 3.6%, `fix_arch30_sil` 4.017 / 2.8%, `pbrs_arch30` 3.205 / 0.6%, `pbrs` 1.380 / 0.0%.

Two 1B-step runs on Colab L4 (seed 0, default reward, JG-Eval v1 every 100M steps):

| run | network | wall time | 100M | 500M | 1B mean ante | 1B win rate (95% CI) |
|---|---|---:|---:|---:|---:|---|
| `v060_silu_1B` | 256×3 SiLU | 3,889s | 4.583 / 3.7% | 5.267 / 8.6% | 5.720 | 16.3% (14.1–18.7%) |
| **`v060_silu_2x256_1B`** | **256×2 SiLU** | **3,706s** | 4.634 / 3.9% | 5.641 / 11.7% | **6.069** | **19.7% (17.4–22.3%)** |

![Cross-engine progression 0.3.1 to 0.6.0](figures/progress_all_engines.png)

### What the 0.6.0 1B agent does (and where it loses)

[results/2026-12-13_behavior_v060_1B.json](../results/2026-12-13_behavior_v060_1B.json), [results/2026-12-13_hazard_v060_1B.json](../results/2026-12-13_hazard_v060_1B.json), [BEHAVIOR_V060_1B.md](BEHAVIOR_V060_1B.md) ([繁體中文](BEHAVIOR_V060_1B.zh-TW.md)): 197 wins / 1,000 games, mean ante 6.069.

- **Hands & actions:** Pair (29.7%) and Two Pair (28.9%) make up 58.6% of hands in winning games (High Card dropped from 43% in 0.4.0 to 11.9%, while Straight + Flush + Full House rose from <6% to 24.8%). `PLAY_BEST` is 26.8% of all actions vs 1.4% manual `PLAY`.
- **Jokers & economy:** Mean cash in wins is $161.64 (Green Joker held in 91 wins, Banner 70, Abstract 63, Bull 62, Blue 60, Bootstraps 60). Decaying jokers are bought and cycled out (Ice Cream: 235 bought / 160 sold; Popcorn: 213 / 80). Rerolls rose to 7.41/game and vouchers to 2.73/game (4.28/win).
- **Mortality:** Only 0.7% die at Ante 1 Small Blind (6.0% total in Ante 1). 673 losses occur in Antes 4–8 (510 at Boss Blinds), still dying with $52.86 unspent cash on average. Deadliest bosses: Violet Vessel 87.2% (41/47), Crimson Heart 52.5% (21/40), Verdant Leaf 41.8% (33/79), Amber Acorn 26.9% (21/78), The Mouth 25.3% (59/233).

![Engine 0.6.0 1B hazard by blind](figures/hazard_by_blind_v060_1B.png)

![Engine 0.6.0 1B boss hazard](figures/boss_hazard_v060_1B.png)

### What the 0.4.0 1B agent does (historical)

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

## 5. Findings by engine and experiment

Each finding applies to the named engine, configuration and measured seeds. Early bottlenecks and default settings are historical; a negative screening run does not rule out a method under every configuration.

1. **The audited game is much harder for the agent.** Same trainer and budget: the pre-audit engine reached up to 1.9% wins; 0.3.1 reached 0.1%. The trainer did not change. The engine did: its rules (section 2), and also its observation and actions, so this comparison cannot tell how much each part contributed.
2. **Most games were lost in ante 1, by not scoring enough, because the observation did not say which cards form the best hand.** On 0.3.1, 34% die at the first small blind. Engine 0.4 adds that information per card (same-rank count, same-suit count, in the best hand) and nothing else: mean ante at 100M goes from 1.73 to 3.98, wins from about 1 to 9–10 per 1,000, and deaths at the first small blind from 34% to under 2% (3 seeds each). This was a large gain in the 0.3.1/0.4 comparison; Boss blinds from Ante 4 onward remained a bottleneck in those runs.
3. **Lower entropy helped more than reward shaping** on the pre-audit engine (one seed each, so a lead, not a result).
4. **Faster is not better.** Shared trunk + relevant heads is 30% faster, but at 100M steps it reaches mean ante 1.29 against 1.73 for the base, and it ties the base by wall clock only around 10 minutes. At 50M the shared trunk alone looked like free speed (+28.7% SPS, same learning); that reading was wrong. The two options have not been tested separately at 100M.
5. **Batch size alone (4096) did not help on 0.3.1 at 50M** (+14% SPS, slightly lower mean ante). **Doubling the envs with it does help on 0.4:** 2048 envs with batch 4096 is 16–28% faster and reaches mean ante 4.27 at 100M (3 seeds on L4) against 3.96–3.99, so it is the configuration to use for longer runs.
6. **Short comparisons mislead.** On engine 0.3.1 the learning curves separate only after 50M steps: every config was within noise at 50M (relheads had one lucky seed). Compare at 100M steps or more, at least 3 seeds, by time to reach a target.
7. **Tried and not kept** (slower or no change end to end): values computed after the rollout instead of during it (about 5% slower on T4); one GEMM for the first layers of policy and value; `--epoch-graph`.
8. **One T4 is at its limit.** Lossless options (alignment to Tensor Core shapes, pinned uploads, a static-feature cache) added at most 1.5% on engine 0.4. Six optimizations that do not change the math gave no end-to-end gain; under full load the GPU runs at about 1,125 MHz (thermal and power limited). More speed now needs a smaller input (for example Deep Sets over the shop and pack slots) or a faster GPU.
9. **On 0.3.1, low entropy (0.01 → 0.001) learns fastest early and then stalls.** It leads the base up to 75M (1.52 vs 1.31) and trails at 100M (1.58 vs 1.73, 3 seeds each). The entropy collapses and the KL early stop cuts almost every later update. So finding 3 does not carry over to the audited engine as is; a schedule that ends higher than 0.001, or a larger `target_kl` late in training, are the next things to test. The default stays 0.06 → 0.025.
10. **Longer training improved the recorded 0.4 run.** The 2048-env run goes from mean ante 3.07 at 100M to 5.01 at 1B (wins 0.7% → 5.8%) and has not flattened (one seed).
11. **Showing rule-relevant state helps the targeted situation but not always the average.** Engine 0.5 shows the boss hand rules: The Mouth deaths drop from 50% to 36%, mean ante is unchanged at 100M. Engine 0.4's hand features changed the most common decision and doubled mean ante.
12. **The agent dies rich.** Late losses hold $49–65 (interest stops at $25) and almost full joker slots, so spending remains a gap (still $52.86 in 0.6.0 1B late losses).
13. **Network choices produced larger gains in these screening runs.** Across 31 screening runs on 0.5.0 and 18 runs on 0.6.0, shrinking/shallowing the MLP (`256×3`, `256×2`, `128×2`), switching `tanh → SiLU`, and adding `Deep Sets` over slots produced the largest gains (+0.35 to +0.68 mean ante at 100M). `256×2 + SiLU` reached 5.13 / 7.9% at 100M and **6.069 / 19.7%** at 1B steps. The 100M result exceeded the recorded 0.4.0 1B result with one tenth as many steps, but this cross-engine comparison does not isolate a network-only sample-efficiency gain.
14. **Aggressive data reuse hurts PPO here.** Importance subsampling (`issub` 3.12), 4 update epochs (`epochs4` 3.78), and Self-Imitation Learning (`sil` 3.98 on 0.5; 4.02–4.20 on 0.6) all degrade performance. Value-head tweaks (PopArt, Huber, quantile) are flat; HL-Gauss gives a small +0.13 bump; `symlog` hurts (4.01).
15. **Sparse reward with archive restarts performed well in the recorded 0.6 trials.** `minimal` reward alone had reached mean Ante 1.05 on 0.4.0. On 0.6.0, restarting 30% of episodes from Ante ≥ 4 snapshots (`v060_minimal_arch30`) reached **4.58 / 2.9%** and **4.64 / 4.5%** across two seeds, close to the shaped-reward base's mean Ante 4.57. The tested shaped-reward archive runs did not improve that baseline. These observations motivate archive/shaping comparisons on the same engine; they do not prove that archive restarts generally replace shaping or identify the sole cause of the earlier failure.
16. **The tested potential-based reward shaping (`pbrs`) configuration underperformed.** Alone it stalls at 1.38 (0% wins); even with archive restarts it only reaches 3.21 (0.6% wins).
17. **Boss visibility + `PLAY_BEST` shift the bottleneck to Ante 8 Showdown Bosses.** The Mouth hazard fell from ~50% (0.4.0) → 36% (0.5.0) → 25.3% (0.6.0 1B), and Ante 1 Small Blind deaths are down to 0.7%. The top remaining wall is Violet Vessel (87.2% hazard, 3× chips target), which requires xMult scaling rather than flat +Chips/+Mult jokers.
18. **Stage-2 fine-tuning improved the recorded Engine 0.6.0 policy (19.7% → 37.2%).** Fine-tuning `v060_silu_2x256_1B/ckpt_1000013824.pt` with `configs/reward/terminal_focus.json` (`win_reward=10.0, lose_base=-1.0, blind_clear=0.1, ante_progress=0.1`, all shop/reroll/sell shaping zeroed), fresh starts and 60-iter critic warmup reached **37.2%** (`mean_ante 6.571`) after 150M further steps (~9 min on Colab L4). The **25.0%** default-reward reference (`s2_default_arch5`) also differed in reset distribution (Ante ≥ 5 archive, probability 0.4) and warmup (30 iterations), so this is not a reward-only control. Pure sparse `pure_win.json` reduced early survival (`a2=83.2%–88.4%`) in the tested `gamma=0.99` setup; progress shaping and longer discount horizons remain hypotheses to test under matched conditions.
19. **Boss-legal smart `PLAY_BEST` + Amber-Acorn-safe Joker optimal ordering (Engine 0.7.0) adds 10.7 percentage points zero-shot.** Evaluating the 0.6.0 Stage-2 champion (`37.2%`) zero-shot on Engine 0.7.0 jumped win rate to **47.9%** (`mean_ante = 7.012`) with zero Engine 0.7.0 training steps (and the 1B 0.6.0 baseline jumped 19.7% → **29.2%**). Boss hazards plunged on Cerulean Bell (16.9% → 5.0%), The Ox (18.2% → 4.3%), The Mouth (15.9% → 7.6%), The Needle (21.1% → 15.4%), and The Wall (18.6% → 13.4%).
20. **The recorded 0.7 configurations differed by 8.9 percentage points at 200M; further fine-tuning reached 69.7%.** Larger discounts retain more distant terminal signal: `0.99^250 ≈ 0.08`, `0.995^250 ≈ 0.29`, and `0.997^250 ≈ 0.47`. The `γ=0.995` and `γ=0.99` runs recorded **61.2% versus 52.3%** at 200M, but critic warmup also differed (80 versus 40 iterations), as did the total horizon (400M versus 200M) that determines the entropy schedule. The data therefore do not isolate gamma's effect. The longer run reached **63.6%** at 350M; Stage-3 low-LR polish (`γ=0.997`, `LR=2e-5`, `ent 0.01→0.003`) reached **69.7%** (`mean_ante 7.373`, four evaluation streams totaling 4,096 games: **68.19%**, separate stochastic evaluation: **65.3%**). These configurations each have one recorded training seed. The final policy averaged 15.0 rerolls/game; Ramen, Throwback and Card Sharp were frequent winning jokers.
21. **Engine 0.8.0 combines faster macro actions with a 69.68% published four-stream result.** The from-scratch pure-macro run (`--disable-action-types 0 1 2 --relevant-heads`, `terminal_focus.json`, gamma 0.995, cosine LR, PPG=2) reached **20.5% at 25M**, **41.0% at 50M** and **47.9% at 100M**. Its recorded wall time is **747 seconds (12 min 27 s)**; the earlier approximately 10-minute figure was a throughput-derived training-time estimate. The 25M versus 1B comparison to the 0.6.0 baseline uses about 40 times fewer simulator steps, but changes the engine, macro actions and training recipe, so it does not isolate a PPO effect. The published 0.8 champion won **2,854/4,096 games (69.677734375%)** across four evaluation seeds; its peak stream was **718/1,024 (70.1171875%)**, with a separate stochastic result of **686/1,024 (66.9921875%)**. Its 1,024-game Endless evaluation reached median Ante 10, maximum Ante 11 and a maximum single-hand score of 4,427,691 without Endless training. The full-action Gold Stake transfer yielded **1/1,024 wins**, mean Ante **3.468** and mean episode length **909.61**. That negative result motivates testing action/reward changes; it does not establish that a specific replacement is necessary or sufficient.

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
| `2026-12-12_methods_screening_v050.json` | public: `screening_v050/`, `logs/screening_v050_*_logs.tgz` |
| `2026-12-13_v060_100M.json` | public: `screening_v060/`, `logs/v060_L4_logs.tgz`, `logs/v060_T4_logs.tgz`, `logs/tb_L4.tgz` |
| `2026-12-13_v060_silu_1B.json` | public: `v060_silu_1B/` (`model.safetensors` + 10 checkpoints), `logs/v060_silu_1B_logs.tgz` |
| `2026-12-13_v060_silu_2x256_1B.json` | public: `v060_silu_2x256_1B/` (`model.safetensors` + 10 checkpoints), `logs/v060_silu_2x256_1B_logs.tgz`, `recovery/v060_silu_2x256_1B/` |
| `2026-12-13_behavior_v060_1B.json`, `2026-12-13_hazard_v060_1B.json` | public on GitHub (`results/`) and Hub (`behavior/`) |
| `2026-12-13_stage2_v060.json`, `2026-12-13_behavior_s2_v060.json`, `2026-12-13_hazard_s2_v060.json` | public on GitHub (`results/`) and Hub (`v060_stage2/`, 43 files, SHA-256 verified) |
| `2026-12-13_v070_zeroshot.json`, `2026-12-13_hazard_v070_zeroshot.json` | public on GitHub (`results/`); zero-shot eval of 0.6.0 checkpoints on Engine 0.7.0 |
| `2026-12-13_v070_stage2_stage3.json`, `2026-12-13_behavior_v070_champion.json`, `2026-12-13_hazard_v070_champion.json` | public on GitHub (`results/`) and Hub (`v070_stage2_stage3/`, 54 files, 22/22 LFS SHA-256 verified, 311 total `SHA256SUMS` entries) |
| `2026-12-14_v080_release.json`, `2026-12-14_endless_v080.json`, `2026-12-14_behavior_v080_champion.json`, `2026-12-14_hazard_v080_champion.json` | public on GitHub (`results/`) and Hub (`v080_release/`, 56 files, 24/24 LFS SHA-256 verified, 367 total `SHA256SUMS` entries) |
| `2026-12-14_v090_release.json`, `2026-12-14_endless_v090.json` | public on GitHub (`results/`) and Hub (`v090_release/`, 72 files, 45/45 LFS SHA-256 verified, 439 total `SHA256SUMS` entries) |
| `2026-12-14_v0100_release.json`, `2026-12-14_endless_v0100.json` | public on GitHub (`results/`) and Hub (`v0100_release/`, 124 files / 330 MB, 34/34 LFS SHA-256 verified, 563 total `SHA256SUMS` entries) |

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


## 2026-12-13 — Engine 0.6 merge & complete Hub publication

- [Raw recovery record](../results/2026-12-13_colab_recovery.json): 51 runs, original evaluation JSON, flags, wall time and locally measured artifact hashes. L4 (`687f4976`) and T4 (`cc776b91`) checkouts differ; keep their provenance distinct.
- [Structured 0.6 results](../results/2026-12-13_v060_100M.json), [SiLU 256×3 1B](../results/2026-12-13_v060_silu_1B.json) (163/1,000 wins, mean ante 5.720), and [SiLU 256×2 1B](../results/2026-12-13_v060_silu_2x256_1B.json) (197/1,000 wins, mean ante 6.069): all indexed in `results/index.csv`. Single training seed for both 1B runs; historical recorded evaluations, not reruns or controlled cross-engine comparisons.
- [Complete Hub publication](https://huggingface.co/Soane/joker-guide-checkpoints): all 46 Engine 0.6.0 artifacts — single-file `model.safetensors` and all 10 checkpoints (100M–1B) for both `v060_silu_2x256_1B/` and `v060_silu_1B/`, all 18 screening checkpoints under `screening_v060/`, all log/TensorBoard archives (`logs/v060_*_logs.tgz`, `logs/tb_L4.tgz`), and `behavior/` files — are uploaded and SHA-256 verified against `SHA256SUMS` (214 total entries).
- PR #48 is merged into `main` (`44afc2db947e86861e979d3d0714a3bf5259768b`). GitHub Release tag `v0.6.0` is ready for owner trigger via `.github/workflows/release.yml`. Legacy 0.4 Hub default retained for compatibility.

## 2026-12-13 — Engine 0.6.0 Stage-2 Fine-Tuning (37.2%) & Engine 0.7.0 Zero-Shot (47.9%)

- **Stage-2 configuration comparison on Engine 0.6.0** ([results/2026-12-13_stage2_v060.json](../results/2026-12-13_stage2_v060.json), archived on Hub under `v060_stage2/`, 43 files / 215.2 MB, 17/17 LFS SHA-256 verified, `SHA256SUMS` updated to 257 entries). Reward, reset distribution and critic warmup vary across configurations; these are not all single-variable comparisons:
  - `s2_terminal_fresh` (`terminal_focus.json`, fresh starts, 60-iter critic warmup): **37.2%** at 150M (`mean_ante 6.571`, `ckpt_150011904.pt` sha256 `9f249fae...`, `.safetensors` sha256 `751fcd83...`), 35.6% at 200M.
  - `s2_terminal_arch5` (`terminal_focus.json`, Ante≥5 archive): **32.3%** at 150M (`mean_ante 6.617`).
  - `s2_purewin_arch5` (`pure_win.json`, Ante≥5 archive): **28.6%** at 200M (`mean_ante 5.881`).
  - `s2_default_arch5` (default shaping reward, Ante ≥ 5 archive with probability 0.4, 30-iter critic warmup): **25.0%** at 150M (`mean_ante 6.403`).
- **Engine 0.7.0 (`exp/engine-07`) zero-shot evaluation** ([results/2026-12-13_v070_zeroshot.json](../results/2026-12-13_v070_zeroshot.json)):
  - `v060_silu_2x256_1B` (19.7% on 0.6.0) → **29.2%** (`mean_ante 6.453`) zero-shot on 0.7.0.
  - `s2_terminal_fresh_150M` (37.2% on 0.6.0) → **47.9%** (`mean_ante 7.012`) zero-shot on 0.7.0.
  - `s2_terminal_arch5_150M` (32.3% on 0.6.0) → **46.7%** (`mean_ante 6.962`) zero-shot on 0.7.0.
  - Note: Engine 0.7.0 upgrades (`smart_play_best_mask` + `optimize_joker_order`) change the macro-action semantics while keeping observation/action layout identical (608 compact obs / 77 action mask); cross-engine comparisons are descriptive, not a controlled single-engine comparison.

## 2026-12-13 — Engine 0.7.0 Stage-2/3 Champion (69.7%) & Multi-Seed Generalization Audit

- **Engine 0.7.0 Stage-2 & Stage-3 fine-tuning** ([results/2026-12-13_v070_stage2_stage3.json](../results/2026-12-13_v070_stage2_stage3.json), archived on Hub under `v070_stage2_stage3/`, 54 files / 220.2 MB, 22/22 LFS SHA-256 verified, `SHA256SUMS` updated to 311 entries, Hub `config.json` `latest_policy` updated):
  - `v070_s2_g990_200M` (`γ=0.99`, `LR=5e-5`, 40-iter critic warmup, 200M schedule horizon): **52.3%** at 200M (`mean_ante 7.182`).
  - `v070_s2_g995_400M` (`γ=0.995`, `LR=5e-5`, 80-iter critic warmup, 400M schedule horizon): **61.2%** at 200M (8.9 percentage points above the other configuration), **63.6%** at 350M (`mean_ante 7.241`), 61.9% at 400M (`mean_ante 7.311`). Warmup and entropy schedules differ alongside gamma.
  - `v070_s3_polish_200M` (from 350M 63.6% ckpt, `γ=0.997`, `LR=2e-5`, `ent 0.01→0.003`): **69.7%** at 100M (`mean_ante 7.373`, `a2 98.2%`, `a3 96.0%`, `model.safetensors` sha256 `2402a919...`).
- **Four evaluation streams, 4,096 games total**: `seed=20261211` **69.7%** (separate stochastic run **65.3%**), `seed=42` **68.2%**, `seed=999999` **67.9%**, `seed=7777777` **67.0%** → **2,793/4,096 wins, 68.1884765625%**. The results show similar performance across these evaluation streams. They do not prove zero memorization, and each policy still comes from one training seed.
- **1,024-game champion behavior & boss hazard** ([results/2026-12-13_behavior_v070_champion.json](../results/2026-12-13_behavior_v070_champion.json), [results/2026-12-13_hazard_v070_champion.json](../results/2026-12-13_hazard_v070_champion.json)): 714/1,024 wins, 0/1,024 Ante 1 Small Blind deaths, 79.0% reach Ante 8 Boss (88.3% clear), Violet Vessel hazard 87.2% → **36.4%**, Verdant Leaf 43.2% → **3.5%**, 15.0 rerolls/game, top xMult finishers Ramen (177 wins), Throwback (171), Card Sharp (155). See [RELEASE_0.7.0.md](RELEASE_0.7.0.md).

## 2026-12-14 — Engine 0.8.0: from-scratch learning, 69.68% across 4,096 games, and Endless Mode

- **Engine 0.8.0 experiments** ([results/2026-12-14_v080_release.json](../results/2026-12-14_v080_release.json), archived on Hub under `v080_release/`, 56 files / 250.3 MB, 24/24 LFS SHA-256 verified, `SHA256SUMS` updated to 367 entries):
  - `v080_scratch_macro_100M` (no pretraining, pure macro `--disable-action-types 0 1 2 --relevant-heads`): **20.5%** at 25M, **41.0%** at 50M, **491/1,024 wins (47.94921875%)** at 100M, mean Ante **6.869**. The full run records **747 seconds**; earlier 2.5/5/10-minute captions were approximate training-time estimates, not the archived total wall time.
  - `v080_champ_s4_300M` (0.7.0 → 0.8.0 transfer, 272.3k FPS): the selected **250M** checkpoint won **707/1,024 (69.04296875%)**, mean Ante **7.262**.
  - `v080_boss_arch6_200M` (Ante ≥ 6 archive, 262.2k FPS): **711/1,024** on `20261211`, **711/1,024** on `42`, **714/1,024** on `999999`, **718/1,024** on `7777777` → **2,854/4,096 (69.677734375%)** pooled. The separate stochastic run on `20261211` won **686/1,024 (66.9921875%)**.
  - `v080_gold_stake_200M` (Gold Stake transfer, full action heads): the selected **200M** checkpoint won **1/1,024 (0.09765625%)**, mean Ante **3.468**, mean episode length **909.61**; the recorded SELECT stall is a negative result.
- **Endless Mode (1,024 games per policy, zero Endless training)** ([results/2026-12-14_endless_v080.json](../results/2026-12-14_endless_v080.json)): Champion reaches **median Ante 10** (`53.4%` Ante 10+, `8.7%` **Ante 11**), **max single-hand score `4,427,691` chips** (run total `28.3M`); 100M scratch model reaches **Ante 11 / `1,170,058` chips**. See [RELEASE_0.8.0.md](RELEASE_0.8.0.md).

## 2026-12-14 — Documentation and denominator correction

The published 0.7 and 0.8 evaluation records contain 1,024 games per stream. Four deterministic streams therefore total 4,096 games. The corrected 0.8 pooled rate is 2,854/4,096 = 69.677734375% (69.68% for display); the former 69.65% label averaged rates rounded to one decimal place. Documentation now distinguishes evaluation seeds from independent training seeds, recorded wall time from throughput estimates, and each release's own artifacts and evaluation setup. Engine 0.9 was published separately later on the same date. Numeric observations, checkpoint files and training code are unchanged by this correction. Historical figures may retain their original labels; the raw JSON and corrected tables govern.


## 2026-12-14 — Engine 0.9.0 published artifacts and corrected comparisons

Source and artifacts are now published as [v0.9.0](https://github.com/Sunalamye/joker-guide/releases/tag/v0.9.0), with weights, logs and evaluations under [HF `v090_release/`](https://huggingface.co/Soane/joker-guide-checkpoints/tree/b29cf66f246d995dae158726c34365e0677635ab/v090_release). The [ordinary-mode record](../results/2026-12-14_v090_release.json) and [Endless record](../results/2026-12-14_endless_v090.json) preserve the measured observations.

- **White Smart-Tarot, 150M:** 3,438/5,000 deterministic wins (68.76%) across five evaluation seeds. Seed `1000001` gives 702/1,000 deterministic and 688/1,000 stochastic; the canonical `20261211` gives 686/1,000 and 661/1,000. These are results for one trained policy, not five independently trained models. The 68.8% stochastic value cannot be compared to another seed as a matched benchmark gain.
- **Red Gold transfer, 200M:** 41/5,000 wins (0.82%), pooled mean Ante 4.4528 and Ante ≥ 2 rate 93.18%. This is the released multi-stream checkpoint; the original `1000001` training-evaluation curve peaks at 150M (7/1,000), versus 4/1,000 at its 200M endpoint. Its 1.3% audit maximum is 13/1,000 on `20260707`.
- **Plasma Gold transfer, 100M:** 43/5,000 wins (0.86%), pooled mean Ante 4.8396 and Ante ≥ 2 rate 98.14%. The Red Gold scratch 150M comparison has only 4/4,000 wins (0.10%) and lacks the fifth stream. Reset distributions, reward schedules, initialization histories and training budgets differ, so these observations do not isolate a transfer-learning effect.
- **Red Endless:** the 100M checkpoint has the largest observed single hand (14,889,985), while the 250M checkpoint has the highest recorded Ante ≥ 11 rate (209/1,024, 20.41015625%) and a different maximum hand (8,516,123). Both reached Ante 12. The default 250M safetensors and the separate `model_100M_peak_score.safetensors` are distinct policies.
- **Plasma Endless:** the 250M checkpoint reaches Ante 12; the released 300M checkpoint reaches at most Ante 11. The largest observed Plasma hand, 5,026,564, belongs to 50M. All these Endless evaluations contain 1,024 games per checkpoint. Reaching an Ante is not evidence of clearing that Ante's Boss.
- **Cross-version baselines:** the 0.8 Gold record is 1/1,024 wins, mean Ante 3.4677734375 and Ante ≥ 2 rate 92.1875%. The 0.8 Endless champion's Ante ≥ 11 rate is 89/1,024 (8.69140625%). The original 0.9 figures used rounded or mismatched baseline values; the corrected [0.9 guide](RELEASE_0.9.0.md) reports the actual denominators and checkpoint identities instead of treating 8.25× or 2.5× labels as controlled effects.
- **Mutation-testing scope:** the recorded selected core run has 78 caught mutants, 2 timeouts, 1 unviable mutant and 1 survivor classified as equivalent in the original report. Selected `play_best` functions have 77 caught, 3 timeouts and 17 survivors. Those survivors do not have a complete equivalence proof; see [MUTATION_TESTING.md](MUTATION_TESTING.md). No new mutation execution is claimed by this documentation correction.

The 0.9 hero and charts remain archived assets. Their old four-stream, memorization, multiplier and mixed-checkpoint captions are superseded by these corrected descriptions. Numeric experiment observations, model weights and training code are unchanged by the documentation update.


## 2026-12-14 — Engine 0.10.0 Release: Zero-Alloc Speedups, Grandmaster Legal Rules, Exact CRN, 5-Stage Curriculum & Architecture Audit

- **Engine 0.10.0 experiments** ([results/2026-12-14_v0100_release.json](../results/2026-12-14_v0100_release.json), [results/2026-12-14_endless_v0100.json](../results/2026-12-14_endless_v0100.json), archived on Hub under `v0100_release/`, **124 files / 330.0 MB**, 34/34 LFS SHA-256 verified, `SHA256SUMS` updated to **563 entries**, Hub `config.json` `latest_policy` & `README.md` updated to `0.10.0`):
  - **Engine & protocol upgrades**: zero-alloc `write_action_mask_bool`, `step_env_info_fast`, optional `--auto-forced` (-13.6% to -19.2% decision steps/episode; ~110–120k decision-steps/s ≈ 155–168k raw steps/s on T4), legal Balatro 1.0.1o Grandmaster rules (`Brainstorm` slot-0 + dual `Blueprint+Brainstorm` chaining, `JokerPhase` switching, pre-play legal hand ordering for `Photograph+HangingChad` / `Glass` / `Steel` / `Baron`, `DNA` Hand-1 clone, `RideTheBus`/`Obelisk`/`TheOx`/`TheTooth` guards, `Blackboard`/`Bloodstone` suit-index fixes), 40-bucket quadratic AMS frontier archive, PPG-detached 8-Ante right-censored survival hazard head (`--hazard-coef`), dynamic FP16 loss scale clamped to `[1.0, 2^24]`, hard `torch.isfinite` checkpoint save gate, and exact per-episode explicit-seed CRN pairing in `eval_compare.py` (`--save-per-ep`, `--compare-to`).
  - **White Stake value-head ablation (Red Deck, 100M decision steps ≈ 140M raw, 5-stream 5,000-game exact CRN of one trained checkpoint per row)**:
    - `v010_white_red_mse_100M` (`256×2 MLP`, **MSE**, `γ=0.997`): **3,427 / 5,000 = `68.54%`** (`684 / 667 / 691 / 681 / 704` per 1,000 games; peak stream `70.40%` on `9999999`, `mean_len 145.3`), exact CRN vs 0.9.0 (`1000001`): `Δwin = +1.40 pp` (`[-2.40, +5.20]`, McNemar `p=0.5049`).
    - `v010_white_red_clean_100M` (`HL-Gauss + frozen-encoder Hazard 0.15`): **3,248 / 5,000 = `64.96%`** (`mean_len 135.9`, CRN vs 0.9.0 `-2.90 pp`, `p=0.1567`). Unfrozen-encoder `v010_white_red_100M`: `3,257 / 5,000 = 65.14%`. **Finding (negative control)**: on Welford-bounded `terminal_focus` rewards (`[-0.3, +1.8]`), continuous MSE beats 51-bin HL-Gauss by **+3.58 pp**.
  - **5-Stage Plasma Stake Curriculum (`HL-Gauss + Hazard 0.15`, 100% NaN-free after replacing static-FP16 Purple run)**:
    - Stage 1 Black (`60M`): **142 / 1,000 = 14.20%** (`ante 5.985`, `A>=2 99.8%`).
    - Stage 2 Blue (`60M`, AMS): **150 / 1,000 = 15.00%** (`ante 5.822`, `A>=2 98.2%`).
    - Stage 3 Purple (`80M`, AMS, `v2` clean `--dynamic-loss-scale` restart after initial static `--epoch-graph` run hit FP16 NaN at 38.4M steps): **40 / 1,000 = 4.00%** (`ante 5.282`, `A>=2 98.2%`).
    - Stage 4 Gold AMS (`120M`): **7 / 1,000 = 0.70%** (`ante 4.604`, CRN vs 0.9.0 `+0.20 pp`, `p=0.7539`).
    - Stage 5 Gold Terminal (`100M`, fresh): **35 / 5,000 = 0.70%** across 5 evaluation streams (`5 / 7 / 6 / 9 / 8` per 1,000, `ante 4.740`, `A>=2 98.3%`).
  - **Endless Mode 40-Bucket AMS (`HL-Gauss`, 1,024 games det, `seed=1000001`)**:
    - Red (`v010_endless_red_ams_150M` @150M): **6 / 1,024 (`0.59%`) reach Ante ≥ 12** (`max_hand 9,378,281`, `p95 849,469`, `mean_ante 8.736`).
    - Plasma (`v010_endless_plasma_ams_150M` @50M / @100M): @50M **95 / 1,024 (`9.28%`) reach Ante ≥ 11**, max hand **`5,499,025`**; @100M P95 **`592,208`**.
  - **Architecture audit (`DeepSets 512` vs `Entity Self-Attention Transformer`)**:
    - `DeepSets 512×2` (`1.80M` params, 48.1k dec-steps/s): Plasma Blue `47 / 1,000 (4.70%)` (30M scratch) → Plasma Gold **`0 / 1,000 (0.00%)`** (60M AMS, CRN `-0.50 pp`, `p=0.0625`) — additive sum-pooling loses pairwise shop-vs-joker identity on Gold Stake.
    - `Entity Self-Attention Transformer` (2L Pre-LN, `810,698` params, 10.7k dec-steps/s): Red White **5M scratch probe** reaches **`mean_ante 4.781`**, **`Ante>=2 97.5%`**, **`3 / 1,000 (0.30%)` win** (~4× early sample efficiency vs MLP at ~11× higher step cost → motivates an **Event-Driven Shop/Pack/Boss-Only Entity Transformer** in Engine `0.11.0`).
- **Mutation testing (`cargo-mutants 27.1.0` on Colab High-RAM CPU `jg-v010-cpu`)**: 53 core viable mutants across `v0.9.0..exp/engine-010` (`action_mask.rs`, `info.rs`, `step.rs`) → **53/53 killed (100.0%, 0 missed: 52 caught + 1 timeout)** after pruning 7 redundant guards in `step.rs` and adding `v010_tests.rs` (**437/437** Rust tests & **50/50** Python tests green). See [MUTATION_TESTING.md](MUTATION_TESTING.md) and [RELEASE_0.10.0.md](RELEASE_0.10.0.md).
