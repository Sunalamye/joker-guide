# Reference

[繁體中文版本](REFERENCE.zh-TW.md) · [README](../README.md)

Technical reference for **Engine 0.9.0**: architecture, observation/action interfaces, reward configuration, training scripts and tests. Earlier results and speed experiments below are historical records. Installation is in [INSTALL.md](../INSTALL.md); released model settings are in [RELEASE_0.9.0.md](RELEASE_0.9.0.md).

## Architecture

The game runs in a Rust engine; training runs in Python. There are two ways to connect them:

| Path | Engine / reward execution | Python training |
|---|---|---|
| `pyo3` (fast path) | `joker_core` runs Rust environments and Rust rewards in-process, with rayon threads and the GIL released | `fast_ppo.py`; optional CUDA Graphs, FP16, Inductor, double buffering and zero-copy |
| `pyo3-pyreward` | In-process Rust environment; reward calculated in Python | `fast_ppo.py`, for comparison and diagnostics |
| `grpc` (original path) | Separate `joker_env` server; its response reward is 0 and the Python wrapper calculates the reward | `train_sb3.py` / `train.sh`, or `fast_ppo --backend grpc` |

- **Rust engine** (`rust-engine/`): game rules, state, action validation, action masks. Built two ways: the `joker_env` gRPC server binary, and the `joker_core` Python extension (`rust-engine/py/`, PyO3) that runs the engine in-process.
- **Rewards**: `python-env/src/joker_env/reward.py` (used by the gRPC path) and `rust-engine/src/reward.rs` (used by `joker_core`) implement the same reward; the parity suite checks their outputs under the supplied configurations. Terminal values and per-channel scales come from a shared JSON config (`configs/reward/*.json`).
- **Training**: `fast_ppo.py` (own PPO in PyTorch, MaskablePPO semantics, CUDA Graphs/FP16) or `train_sb3.py` (Stable-Baselines3 MaskablePPO).

## Results by engine version

### Current release: Engine 0.10.0

Engine 0.10.0 (`v0100_release/`, zero-alloc `write_action_mask_bool`, `step_env_info_fast`, `--auto-forced`, legal Balatro 1.0.1o Grandmaster micro rules, 40-bucket AMS, PPG-detached `--hazard-coef`, clamped `--dynamic-loss-scale` + hard `torch.isfinite` save gate, exact per-seed CRN, 53/53 core `cargo-mutants` killed, 437/437 Rust & 50/50 Python tests) records these **exact-CRN deterministic simulator evaluations** ([0.10 release results](../results/2026-12-14_v0100_release.json), [0.10 Endless results](../results/2026-12-14_endless_v0100.json), [RELEASE_0.10.0.md](RELEASE_0.10.0.md)):

| Checkpoint under `v0100_release/` | Deck / stake | Evaluation groups | Wins / actual games | Pooled win rate | Pooled mean Ante |
|---|---|---:|---:|---:|---:|
| `v010_white_red_mse_100M/ckpt_100007936.pt` | Red / White | 5 | 3,427 / 5,000 | **68.54%** (peak 704/1,000 on `9999999`) | 7.2782 |
| `v010_white_red_clean_100M/ckpt_100007936.pt` | Red / White | 5 | 3,248 / 5,000 | **64.96%** | 7.2898 |
| `v010_curr_plasma_s1_black_60M/ckpt_60030976.pt` | Plasma / Black | 1 | 142 / 1,000 | **14.20%** | 5.9850 |
| `v010_curr_plasma_s2_blue_60M/ckpt_60030976.pt` | Plasma / Blue | 1 | 150 / 1,000 | **15.00%** | 5.8220 |
| `v010_curr_plasma_s3_purple_80M_v2/ckpt_80019456.pt` | Plasma / Purple | 1 | 40 / 1,000 | **4.00%** | 5.2820 |
| `v010_curr_plasma_s4_gold_ams_120M/ckpt_120061952.pt` | Plasma / Gold | 1 | 7 / 1,000 | **0.70%** | 4.6040 |
| `v010_curr_plasma_s5_gold_term_100M/ckpt_100007936.pt` | Plasma / Gold | 5 | 35 / 5,000 | **0.70%** | 4.7400 |
| `v010_deepsets512_plasma_blue_30M/ckpt_30015488.pt` | Plasma / Blue | 1 | 47 / 1,000 | **4.70%** | 5.1710 |
| `v010_deepsets512_plasma_gold_60M/ckpt_60030976.pt` | Plasma / Gold | 1 | 0 / 1,000 | **0.00%** | 4.5480 |
| `v010_entity_attn_probe_5M/ckpt_5013504.pt` | Red / White (5M scratch) | 1 | 3 / 1,000 | **0.30%** | 4.7810 |

Endless 40-bucket AMS (1,024 games each, `seed=1000001`): Red `v010_endless_red_ams_150M` @150M reaches **6 / 1,024 Ante ≥ 12 (0.59%)**, max hand **9,378,281**; Plasma `v010_endless_plasma_ams_150M` @50M reaches **95 / 1,024 Ante ≥ 11 (9.28%)** and max hand **5,499,025**; @100M reaches P95 **592,208**.

### Engine 0.9.0

Engine 0.9.0 is merged into main and published as `v0.9.0`. The [0.9 release results](../results/2026-12-14_v090_release.json) contain these **deterministic simulator evaluations** of selected checkpoints:

| Checkpoint under `v090_release/` | Deck / stake | Evaluation groups | Wins / actual games | Pooled win rate | Pooled mean Ante |
|---|---|---:|---:|---:|---:|
| `v090_white_smart_tarot_200M/ckpt_150011904.pt` | Red / White | 5 | 3,438 / 5,000 | **68.76%** | 7.2996 |
| `v090_gold_terminal_200M/ckpt_200015872.pt` | Red / Gold | 5 | 41 / 5,000 | **0.82%** | 4.4528 |
| `v090_plasma_gold_terminal_100M/ckpt_100007936.pt` | Plasma / Gold | 5 | 43 / 5,000 | **0.86%** | 4.8396 |
| `v090_red_gold_scratch_200M/ckpt_150011904.pt` | Red / Gold | 4 | 4 / 4,000 | **0.10%** | 4.1450 |

The first three rows use 1,000 games for each evaluation seed: `1000001`, `20260707`, `7777777`, `9999999`, and `20261211`. The scratch row has only the first four seeds. These are repeated evaluations of one trained checkpoint per row, not five or four independent training runs. The canonical `20261211` results are already included in the five-group totals; do not add the separate canonical file again. Different training histories, seeds and settings prevent these rows from isolating a transfer-learning effect.

For the **White 150M checkpoint**, the selected evaluation seed and canonical seed give different results:

| Evaluation seed | Deterministic | Stochastic |
|---|---:|---:|
| `1000001` | 702 / 1,000 = **70.2%** | 688 / 1,000 = **68.8%** |
| `20261211` (canonical) | 686 / 1,000 = **68.6%** | 661 / 1,000 = **66.1%** |

The stochastic evaluations are separate from the deterministic pooled result. The 70.2% selected-seed score is not the canonical score. See the [canonical evaluation JSON](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/canonical_20261211_evals.json). The Red Gold 200M checkpoint is the published endpoint: its original `1000001` curve has 4/1,000 wins at 200M, versus 7/1,000 at 150M. Its canonical result is 8/1,000 and its five-group total is 41/5,000; the release's `best_checkpoint` label must not be read as the maximum of that original win-rate curve.

**Endless checkpoints measure different outcomes.** Each row below has 1,024 actual games; Ante means reached, not cleared. Source: [0.9 Endless results](../results/2026-12-14_endless_v090.json).

| Run / checkpoint steps | Deck / stake | Median Ante | Maximum Ante | Reached Ante ≥ 11 | Reached Ante ≥ 12 | Maximum single-hand score |
|---|---|---:|---:|---:|---:|---:|
| `v090_endless_red_250M` / 100,007,936 | Red / White | 10 | 12 | 152 / 1,024 (14.84%) | 2 / 1,024 | **14,889,985** |
| `v090_endless_red_250M` / 250,019,840 | Red / White | 10 | 12 | **209 / 1,024 (20.41%)** | 2 / 1,024 | 8,516,123 |
| `v090_endless_plasma_300M` / 250,019,840 | Plasma / White | 9 | 12 | 86 / 1,024 (8.40%) | 1 / 1,024 | 2,030,625 |
| `v090_endless_plasma_300M` / 300,023,808 | Plasma / White | 9 | 11 | 92 / 1,024 (8.98%) | 0 / 1,024 | 1,876,900 |

The Red 100M checkpoint supplies the highest recorded single-hand score (`model_100M_peak_score.safetensors`); the Red 250M published `model.safetensors` supplies the highest recorded Ante ≥ 11 reach rate in that run. The Plasma 300M endpoint did not reach Ante 12; the 250M checkpoint did. Plasma's highest recorded single-hand score, 5,026,564, belongs to its 50M checkpoint. These maxima must remain attached to their respective checkpoints.

All metrics come from the Rust simulator; live-game client validation has not been completed. The 0.9 standard-mode records contain 1,000 games per evaluation group, whereas 0.7/0.8 release groups and these Endless evaluations contain 1,024. Historical 0.9 evaluation commands do not record `n_envs` in these JSON files; the source defaults of 100 for `eval_compare.py` and 256 for `eval_endless.py` are not proof of the historical invocation. Use the returned `episodes` and record explicit environment counts in new evaluations. See [EVALUATION.md](EVALUATION.md).

### Earlier engines

- **Historical release, Engine 0.8.0:** `v080_release/v080_boss_arch6_200M/ckpt_200015872.pt` has **2,854 wins in 4,096 deterministic games (69.68%)**, from four evaluation-seed groups of 1,024 games each; the highest group is **718/1,024 (70.12%)**. These are evaluations of one trained checkpoint, not four independent training seeds. The from-scratch `v080_scratch_macro_100M` checkpoint reaches **47.9%** after about 100M steps; its recorded run wall time is **747 seconds (12.45 minutes)**. See the [raw 0.8.0 results](../results/2026-12-14_v080_release.json) and [release guide](RELEASE_0.8.0.md).
- Releases change engine-assisted actions as well as training settings, so a cross-version increase is not a controlled estimate of a PPO-only improvement. Historical `--episodes 1000` evaluations in the 0.7/0.8 release records completed **1,024 games** per group; that denominator does not apply to the 0.9 standard-mode results above.

- Training speed (engine 0.3.1): **about 130k env-steps/s end to end on a Colab T4**, about 178× the SB3 + gRPC baseline on the same machine (731 env-steps/s). Engine 0.2 reached 189k; 0.3 is slower because its observation and network input are 2.5× wider and its rules do more work per step (details below).
- **Historical engine 0.7.0 champion** (`v070_s3_polish_200M`: SiLU 256×2, Stage-2/3 terminal fine-tuning with `terminal_focus.json` and `γ=0.995 → 0.997` on top of Boss-legal smart `PLAY_BEST` + Amber-Acorn-safe Joker ordering): **mean ante 7.373, win rate 69.7% (95% CI 66.8–72.5%), 98.2% reach ante 2, 96.0% reach ante 3** on JG-Eval v1 deterministic (**68.19% (2,793/4,096) across four evaluation-seed groups**, not four independent training runs; **65.3%** stochastic; [results/2026-12-13_v070_stage2_stage3.json](../results/2026-12-13_v070_stage2_stage3.json), [RELEASE_0.7.0.md](RELEASE_0.7.0.md)). On **unchanged engine 0.6.0**, Stage-2 fine-tuning (`s2_terminal_fresh`, 150M steps, ~9 min on Colab L4) reached **37.2% wins / mean ante 6.571** ([results/2026-12-13_stage2_v060.json](../results/2026-12-13_stage2_v060.json)).

  ![Boss hazard reduction from engine 0.6.0 1B to engine 0.7.0 champion](figures/boss_hazard_v070_champion.png)

- Engine 0.6.0 1B baseline (`v060_silu_2x256_1B`: SiLU 256×2, 2048 envs, batch 4096, one seed, ~62 minutes on one Colab L4 at 274k env-steps/s): **mean ante 6.069, win rate 19.7% (197/1,000, 95% CI 17.35–22.28%), 94.0% reach ante 2, 89.6% reach ante 3** ([results/2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json), [RELEASE_0.6.0.md](RELEASE_0.6.0.md), [BEHAVIOR_V060_1B.md](BEHAVIOR_V060_1B.md)). A 3-layer 256×3 SiLU 1B run reached **16.3% wins / mean ante 5.720** ([results/2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json)).

  ![Loss rate per boss blind for the engine 0.6.0 1B-step agent](figures/boss_hazard_v060_1B.png)

- Historical 1B baseline, engine 0.4.0 (512-512-256 tanh, 2048 envs, batch 4096, one seed, ~63 minutes on one Colab L4): **mean ante 5.01, win rate 5.8% (95% CI 4.5–7.4%), 90% of games reach ante 2** ([results/2026-12-12_v040_big_1B.json](../results/2026-12-12_v040_big_1B.json), [boss hazard plot](figures/boss_hazard_v040_1B.png)). Engine 0.5 also shows the boss rules on hand types (The Eye, The Mouth, The Ox), which cuts deaths at The Mouth from 50% to 36% (and further to 25.3% in 0.6.0 1B) without changing 100M mean ante ([results/2026-12-12_v050_boss_100M.json](../results/2026-12-12_v050_boss_100M.json)).

- Learning, engine 0.4.0 (JG-Eval v1, Red Deck / White Stake, 100M steps, default settings, 3 seeds): **mean ante 3.96–3.99, win rate 0.9–1.0%, 87% of games reach ante 2** ([results/2026-12-12_v040_hand_100M.json](../results/2026-12-12_v040_hand_100M.json)). The only change from 0.3.1 is three helper features per hand card (same-rank count, same-suit count, in the best hand); first-blind deaths fell from 34% to under 2%, and losses now come mostly from the boss blinds from ante 4 on. About 13 minutes of training on one T4.
- Learning, engine 0.3.1 (same protocol): mean ante 1.63–1.81, win rate 0–0.1%; seed 0 reaches ante 2 in 32% of games and ante 3 in 21% ([results/2026-12-12_v031_red_white_s0.json](../results/2026-12-12_v031_red_white_s0.json)). 34% of games end at the very first Small Blind: card selection, not the shop, is the bottleneck. All speed and ablation experiments: [docs/EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md). Engine 0.2 runs (before the audit) reached 0.6–1.9% and mean ante 1.5–1.85; the two are not comparable (the 0.3 rules, observation and actions are different).
- The game engine went through a state-machine audit and rule fixes (see [Correctness](#correctness-and-verification)). The standard Red Deck / White Stake benchmark is described in [docs/EVALUATION.md](EVALUATION.md); report the actual episode count, action mode, evaluation seed and confidence interval from the corresponding result. Other stakes and Endless are separate experiments. Every run, its settings and its evaluation are recorded in [docs/RESEARCH_LOG.md](RESEARCH_LOG.md) and [results/index.csv](../results/index.csv); to cite, see [CITATION.cff](../CITATION.cff). The trained checkpoints and training logs of these runs are on the Hugging Face Hub: [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints) (with `SHA256SUMS`).

## Training speed

For the current release, use the per-run settings and timings in [RELEASE_0.9.0.md](RELEASE_0.9.0.md) and its raw run records. The measurements below were taken on older engines and networks; they do not predict throughput for every 0.9.0 configuration.

### Engine 0.3.1 vs 0.2 (same machine, 2026-12-12)

Colab T4 High-RAM (4C/8T Xeon 2.0 GHz), the fast-path command recorded for that engine in [EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md), 12M-step runs (the 100M run averaged 127k).

| Measurement | engine 0.2 (`30ec4a5`) | engine 0.3.1 |
|---|---|---|
| fast_ppo end to end (env-steps/s) | 181,299 | 128,000–132,000 |
| SB3 MaskablePPO, gRPC, 64 envs × 256 steps | 1,195 | 731 |
| fast_ppo vs SB3 | 152× | 178× |
| Rust env alone (`scripts/env_throughput.py`, 1024 envs, 8 threads) | 1.17M | 0.78M |
| one 16k-sample iteration: rollout / PPO update | 36 / 54 ms | 42 / 82 ms |
| network input (encoder output width) | 690 | 1,701 |
| one step on one core (`examples/step_profile`): rules / full observation | 0.83 / 1.03 µs | 2.17 / 8.24 µs |

Why 0.3 is slower: the PPO update (GPU-bound) grows with the network's first layer, whose input is 2.5× wider (the shop, pack cards and consumables are now in the observation); the rules do more per step (the game's scoring order in f64, every joker effect, packs as a stage); and the compact observation is 520 values instead of 232. The Rust env is overlapped with GPU inference, so it is not the limit. Checked and kept: the terminal observation is allocated only when a game ends (env +11%); not kept, because end to end they changed nothing or were slower (2 runs each): one GEMM for the first layers of the policy and value MLPs, `--epoch-graph`, and computing values after the rollout (−5%). Network changes were compared with 3 seeds by wall-clock time to the same score: `--shared-trunk` + `--relevant-heads` is 31% faster per step but at 100M steps reaches mean ante 1.29 vs 1.73, and `--batch-size 4096` is 14% faster with no learning gain, so the defaults stay ([docs/EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md)).

### Engine 0.2 (history)

End-to-end SPS including the PPO update, dedicated Colab T4, 4C/8T Xeon 2.0 GHz. All runs use the same update ratio as the SB3 baseline: net `512-512-256` (Tanh), `n_epochs=3`, `batch_size=2048`.

| Configuration | SPS | vs SB3 |
|---|---|---|
| SB3 MaskablePPO baseline (gRPC, 64 envs) | 1,756 | 1× |
| fast_ppo + PyO3 + Rust reward (1024 envs) | 52,325 | 29.8× |
| + CUDA Graphs + FP16 | 88,494 | 50.4× |
| + CPU/GPU double buffering | 98,532 | 56.1× |
| + compact obs + zero-copy (2048 envs × 128 steps) | 128,356 | 73.1× |
| Learning-preserving config (1024 envs × 16 steps = 16k samples/iteration, like SB3) + Inductor-fused update | 148,532 | 84.6× |
| + faster best-hand evaluator (pruning + cache; env 608k → 895k env-steps/s) | 164,029 | 93.4× |
| + CUDA-graphed GAE, unscale folded into grad clipping | 169,332 | 96.4× |
| + Inductor-fused rollout inference (`--compile-policy`) + compact observation written directly in Rust (env 1.22M env-steps/s) | **189,326** | **107.8×** |

Where the time went in engine 0.2 (per 16k-sample iteration, ~86 ms): PPO update 53 ms (GPU-bound: 24 minibatches × ~2.05 ms of kernels; GEMMs ~45%, fused Adam ~10% at memory bandwidth), rollout 32 ms (16 steps × 2 half-batch inferences on the GPU, overlapped with the Rust env). Rollout and update cannot overlap without making PPO off-policy.

What the fast path does: Rust engine and Rust reward in-process (rayon, GIL released) → zero-copy pinned buffers and a lossless compact observation (232 dims then, 520 in engine 0.3) → `fast_ppo.py` with one fused masked distribution over the action heads (17 then, 23 in engine 0.3), CUDA Graphs for rollout inference, GAE and the update, FP16 matmuls, Inductor-fused loss and inference, and CPU/GPU double-buffered rollout.

### Learning-efficiency parity (historical Engine 0.2 experiments)

The speed-ups must not reduce learning per environment step compared with SB3's settings. Evaluation: `scripts/eval_compare.py`, 1,000 games on fixed seeds, every env contributes exactly 10 games (an earlier version took the first 1,000 games to finish, which over-weights short losing games; numbers from that version are not used here). Run-to-run variance is large (the same seed differs by up to ±0.5 return because GPU training is not bit-deterministic), so the comparison uses many seeds:

| Mean return (1,000 games) | SB3 geometry: 64 envs × 256 steps, FP32 | Fast config: 1024 × 16, FP16 + all optimizations¹ | Difference (95% CI) |
|---|---|---|---|
| 1M steps | −0.329 (6 seeds, sd 0.19) | −0.464 (8 seeds, sd 0.13) | −0.135 [−0.31, +0.04], p = 0.18 |
| 3M steps | +0.304 (9 seeds, sd 0.32) | **+0.378** (8 seeds, sd 0.20) | +0.075 [−0.18, +0.33], p = 0.57 |

¹ 2 of the 8 seeds ran without the two Inductor flags (`--compile-update`, `--compile-policy`), which change only floating-point rounding. SB3 itself (1 seed, 1M steps): −0.188. Same-geometry fast_ppo was also checked against SB3 at the level of the action distribution, encoder and reward normaliser (`test_fast_ppo_parity.py`). Very large rollouts (1024 × 128 = 131k samples per iteration) do learn more slowly per step, so that historical comparison kept 16k samples per iteration like SB3. Current released runs have their own settings.

## Correctness and verification

- **Fidelity to the real game** ([docs/AUDIT_FULL.md](AUDIT_FULL.md)): engine 0.3.0 was audited item by item against the Balatro 1.0.1o game code (decks, stakes, blinds, all 28 bosses, cards, poker hands, scoring, all 150 jokers, consumables, shop, vouchers, packs, tags, probabilities, state machine, observation). 393 items, none left open (0.3.1 fixes one reward bug found while checking this README: free shop jokers and packs counted as failed purchases); scoring is checked against golden results produced by the game's own code (`scripts/oracle`). Results from earlier engine versions are not comparable.
- **State-machine audit** (`docs/STATE_MACHINE_AUDIT.md`): HSM-9..17 — boss revealed at ante start, observable-capacity caps, deadlock detection, SELECT lock (no infinite SELECT loops), MAX_STEPS (1,500) treated as truncation, shop shaping charged once, VecNormalize/entropy-schedule saved on resume. HSM-18..24 (engine 0.3) — consumable capacity synced when it changes, cards leave the hand at round end, consumable slots as one type, pack steps share the normal step tail, pack selections can be changed, mask type bits agree with their parameter heads, consumable use reported by return value.
- **Game-rule fixes**: Five of a Kind / Flush House / Flush Five were unreachable; The Serpent overfilled the hand; an illegal USE_CONSUMABLE cleared the selection; SELECT/DISCARD hand-type mismatch let a one-card discard earn reward.
- **Mutation testing** ([docs/MUTATION_TESTING.md](MUTATION_TESTING.md)): the log records separate campaigns, selected files/operators, added regression tests and equivalent-mutant classifications, including 0.9 targeted tests in `service/v09_tests.rs`. Reported kill rates apply to those documented scopes; they do not establish complete engine correctness. Phase-transition and hidden-state lifecycle tests are in `state_machine_audit.rs`.
- **Verification**: 22 engine invariants (I1–I22, random games over all decks/stakes), Kani proofs K1–K5, historical-bug property tests (Rust B1–B12, Python P1–P10 run against both the Python and the Rust reward), parity tests (gRPC↔PyO3, Python↔Rust reward comparisons under the configurations covered by the suite, SB3↔fast_ppo distribution/encoder/normalizer, CUDA graph↔eager, compact↔full observation lossless).
- Scoring engine is allocation-free (bitmask hand classifier). History: in engine 0.2 a Rust step went from 22.2 µs to 1.59 µs (best-hand evaluator 2.9 µs → 0.33 µs). Engine 0.3.1 on the Colab T4 High-RAM: rules 2.17 µs and full observation 8.24 µs per step on one core, best-hand evaluator 0.58 µs (`examples/step_profile`, `examples/hand_bench`).

## Environment

### Observation (Engine 0.9.0: 4,343 full / 608 compact dimensions)

One table, `rust-engine/src/game/obs_schema.rs`, defines the layout (163 fields, each dense or an id). Python reads a generated copy (`python-env/src/joker_env/obs_schema.py`, checked in CI) and `joker_env.encoder.SchemaEncoder` encodes it: shared embeddings for joker, consumable and voucher ids, one-hot for small vocabularies.

| Group | Shape | Description |
|-------|-------|-------------|
| Scalars | 34 | score progress, ante, stage, plays/discards, money, hand levels, reroll cost, pack picks left, boss reroll available, ... |
| Selection | 12 | selected hand cards |
| Hand | 12 × 26 | rank, suit, enhancement, seal, edition, face-down, debuffed, forced; plus 3 helper features added in engine 0.4: same-rank count / 4, same-suit count / 5 (flush rules), and whether the card scores in the best hand of the visible cards (0 for face-down and Stone cards) |
| Hand type, deck | 12, 52 | hand type of the selected cards, remaining cards |
| Boss hand rules | 12, 12 | engine 0.5: which hand types the boss blocks right now (The Eye: already played; The Mouth: anything but the first hand) and The Ox's target hand |
| Power | 4 | engine 0.6: log10(best single hand of this or the previous blind / next blind target) / 3 and the same against the ante's boss target (both clipped to ±1), log10(best + 1) / 10, and whether any hand has been played yet |
| Jokers | 8 × 163 | id (150) + face-down, debuffed, Eternal, Perishable, Rental, Negative, Foil, Holo, Polychrome; engine 0.6 adds the accumulated value of growing jokers: chips / 100, mult / 20, log2(x_mult) / 2, counter / 25 (clipped to ±4) |
| Shop | 4 × 233 | each slot is a joker, a consumable or a playing card, with flags and price |
| Boss, deck, stake, vouchers | 28, 15, 8, 32 | |
| Shop vouchers | 3 × 33 | voucher and price |
| Consumables | 4 × 54 | id, Negative, sell value |
| Tags, offered tags | 24, 2 × 24 | tags held, tags offered for this ante's Small / Big blind |
| Shop packs, open pack | 2 × 9, 9 + 5 × 232 | pack kind / size / price, and the cards of the pack being opened |

The compact form (`--compact-obs`, fast path only) stores each id field as one integer (0 = empty). It contains 605 values padded to 608 dimensions and decodes to the same full features; parity tests check this representation.

### Actions

`MultiDiscrete` has **23 heads** (action type, 12 card-select bits, blind, shop slot, sell joker, reroll, skip, use consumable, voucher slot, pack slot, pack card, sell consumable). Engines 0.8.0 and 0.9.0 have **19 action types and a 78-entry action mask**; 0.6/0.7 had 18 types and a 77-entry mask. The current sizes are `[19] + [2] * 12 + [3, 4, 8, 1, 1, 4, 3, 2, 5, 4]`, derived in [`obs_layout.py`](../python-env/src/joker_env/obs_layout.py) from the engine schema:

| ID | Action | ID | Action |
|----|--------|----|--------|
| 0 | SELECT | 9 | SKIP_BLIND |
| 1 | PLAY | 10 | USE_CONSUMABLE |
| 2 | DISCARD | 11 | BUY_VOUCHER |
| 3 | SELECT_BLIND | 12 | BUY_PACK (opens it) |
| 4 | CASH_OUT | 13 | PICK_PACK_CARD |
| 5 | BUY_JOKER (any shop slot) | 14 | SKIP_PACK |
| 6 | NEXT_ROUND | 15 | REROLL_BOSS |
| 7 | REROLL | 16 | SELL_CONSUMABLE |
| 8 | SELL_JOKER | 17 | PLAY_BEST (engine 0.6: select & play best hand; engine 0.7+: Boss-legal, Joker/level-aware + Amber-Acorn-safe Joker ordering) |
| | | 18 | DISCARD_BEST (engine 0.8: keep Steel/Gold/Blue-Seal/pairs/flush draws, prioritize discarding Purple Seal & lowest junk) |

PLAY and DISCARD act on cards already selected with SELECT. The two macros select and act in one step; `EnvInfo.last_action_type` reports PLAY for `PLAY_BEST` and DISCARD for `DISCARD_BEST`. Their engine-side heuristics are part of the evaluated system.

Engine 0.9 adds opt-in smart consumable targeting: `fast_ppo --smart-tarot` or `joker_core.BatchEnv(..., smart_tarot=True)`, both off by default. In a Blind with no manually selected cards, a targeted Tarot/Spectral use can select suitable hand cards through the engine heuristic; manual selection takes precedence, and automatically selected cards are cleared after use. This changes action semantics without adding an action type. See `prepare_smart_consumable_selection` in [`play_best.rs`](../rust-engine/src/service/play_best.rs) and `use_consumable_inner` in [`step.rs`](../rust-engine/src/service/step.rs).

In normal mode, completing Ante 8 ends the run; ante-shifting vouchers affect progression. Engine 0.9 supports Endless training through `fast_ppo --backend pyo3 --endless` or `joker_core.BatchEnv(..., endless=True)`. The engine's Endless win condition is completing the Ante 38 Boss; this implemented boundary is separate from the published policies' measured maximum reached Ante 12. The engine caps normal games at 1,500 steps and Endless games at 6,000. See [`state.rs`](../rust-engine/src/service/state.rs) and [`step.rs`](../rust-engine/src/service/step.rs).

The PyO3 training wrapper currently classifies a finished losing game at ≥1,500 steps as truncated in `step_one`, even though the Endless engine cap is 6,000; it removes the terminal-loss reward in that case and supplies terminal observations for value bootstrapping. Consult [`rust-engine/py/src/lib.rs`](../rust-engine/py/src/lib.rs) when analyzing long Endless episodes; the engine cap and wrapper classification are distinct conditions.

### Game coverage

The 150 jokers, 28 boss blinds, 15 decks, 8 stakes, 32 vouchers, 24 tags, all tarot / planet / spectral cards and the booster packs of Balatro 1.0.1o.

## Reward system and normalization

Reward logic is implemented in [`python-env/src/joker_env/reward.py`](../python-env/src/joker_env/reward.py) and [`rust-engine/src/reward.rs`](../rust-engine/src/reward.rs). Change both when changing logic, rebuild the PyO3 extension, and run the reward parity checks. Terminal values and channel scales can instead be changed through the shared JSON configs. Reward labels such as `v10.1` describe a separate design history from Engine `0.9.0`.

### Reward configs (`configs/reward/`)

| File | Behavior |
|---|---|
| [`default.json`](../configs/reward/default.json) | `RewardConfig` defaults: win +5; loss −2 + 1.5 × ante/8; all standard shaping channels enabled |
| [`terminal_focus.json`](../configs/reward/terminal_focus.json) | Win +10; flat loss −1; blind-clear and ante-progress channels at 0.1; other shaping channels off. Used by historical Stage-2/3, 0.8 fine-tuning, and 0.9 White/Gold terminal runs. |
| [`endless_climb.json`](../configs/reward/endless_climb.json) | 0.9 Endless reward: win +20; flat loss −1; blind-clear scale 0.3 and ante-progress scale 2.0; all other shaping channels off. Enable the game mode separately. |
| [`gold_climb.json`](../configs/reward/gold_climb.json) | 0.9 Gold climb reward: win +15; flat loss −1; blind-clear scale 0.4 and ante-progress scale 0.8; all other shaping channels off. Select deck/stake separately. |
| [`pure_win.json`](../configs/reward/pure_win.json) | Win +5; loss and all shaping channels at 0; an experimental setting |
| [`e4_cap2.json`](../configs/reward/e4_cap2.json) | Win +2 with the remaining default shaping |
| [`minimal.json`](../configs/reward/minimal.json) | Win +2; retain terminal, blind-clear and ante-progress rewards; disable other shaping channels |
| [`shop_fix.json`](../configs/reward/shop_fix.json) | Default shaping plus the shop-specific changes introduced in 0.6 |
| [`pbrs.json`](../configs/reward/pbrs.json) | Terminal rewards plus potential shaping, with hand-written shaping channels off. The shaping discount and terminal/truncation conventions must match the learning objective before invoking policy-invariance conditions. |

Supported keys are `win_reward`, `lose_base`, `lose_progress`, `shop_fix`, `potential`, `potential_gamma`, and `scale` for `blind_clear`, `play`, `discard`, `shop`, `skip_blind`, `consumable`, `cash_out`, `ante_progress`, `joker_shortage`, `idle_penalty`, `boss_tiebreak`. Unknown keys are rejected. `fast_ppo` takes `--reward-config`; the gRPC/SB3 wrappers read the path in `JOKER_REWARD_CONFIG`.

Per-step reward ranges depend on the selected config and state. Consult `RewardCalculator` for the actual calculations instead of applying the historical default-shaping ranges to a terminal-focus model. Default shaping includes play/discard quality, purchases, selling, rerolls, skips, cash-out and progression; accumulated shaping can exceed the terminal reward.

### RewardNormalizer and value heads

`fast_ppo.py::RewardNormalizer` defaults to Welford statistics of **discounted returns**. It divides each immediate reward by the estimated return standard deviation and clips it (default ±10); it does not subtract the mean or guarantee a normal distribution. `--reward-norm quantile` selects an alternative scale estimator. `--value-mode` selects `mse`, `huber`, `symlog`, `hlgauss` or `popart`; choosing a value head does not automatically disable reward normalization. The original SB3 trainer uses its own `VecNormalize` path.

## Training scripts

### `fast_ppo.py`

`python -m joker_env.fast_ppo --help` lists all options. The table shows **CLI defaults**, not the settings of a published champion; use the release results and checkpoint arguments for reproduction.

| Option | Default | Description |
|--------|---------|-------------|
| `--backend` | `auto` | `pyo3` (in-process engine + Rust reward), `pyo3-pyreward` (in-process engine + Python reward), `grpc`; `auto` picks `pyo3` when `joker_core` is installed |
| `--n-envs` / `--n-steps` | 128 / 256 | Environment count / rollout length; release runs override these |
| `--batch-size` / `--n-epochs` | 4096 / 3 | Minibatch size / PPO update epochs |
| `--net-arch` | 512 512 256 | MLP hidden layers |
| `--shared-trunk` | off | Share one MLP between policy and value; effects depend on the experiment |
| `--gamma` / `--gae-lambda` | 0.99 / 0.95 | |
| `--ent-coef` → `--ent-final` | 0.06 → 0.025 | Cosine entropy schedule based on absolute training progress |
| `--target-kl` / `--clip-range-vf` | 0.02 / 0.2 | |
| `--cuda-graph`, `--amp`, `--compile-update`, `--compile-policy`, `--double-buffer`, `--compact-obs`, `--zero-copy` | off | speed options used in the table above (compact obs and zero-copy need `pyo3`) |
| `--epoch-graph`, `--dynamic-loss-scale` | off | optional: whole epoch incl. optimizer step in one CUDA graph (needs `--cuda-graph`); GradScaler-style dynamic loss scale for FP16 (clamped to `[1.0, 2^24]` in 0.10.0) |
| `--auto-forced` / `--hazard-coef` | off / 0.0 | engine 0.10.0: auto-advance single-legal-choice transitions (`CASH_OUT`, unskippable Boss `SELECT_BLIND`); PPG-detached 8-Ante right-censored survival hazard auxiliary head |
| `--save-per-ep` / `--compare-to` | — | `eval_compare.py` (0.10.0): save/load exact per-episode seed-aligned records for Paired Bootstrap 95% CI and exact two-sided McNemar's test |
| `--timing` | off | per-iteration timing breakdown |
| `--deck` / `--stake` | red / white | starting deck and stake by name (`red`, `blue`, ... / `white` ... `gold`); stored in the checkpoint; needs `pyo3` |
| `--endless` / `--smart-tarot` | off / off | 0.9 Endless mode / automatic hand targeting for consumables; use the `pyo3` backend |
| `--reward-config` | none | reward config JSON |
| `--eval CKPT` | — | Evaluation mode (`--episodes`, default 300); use the returned actual episode count |
| `--activation` / `--value-mode` / `--reward-norm` | tanh / mse / welford | Network activation, value loss/head and reward scale estimator |
| `--learning-rate` / `--lr-schedule` | 3e-4 / constant | Optional `cosine` schedule; `--lr-final` defaults to 10% of the initial rate |
| `--relevant-heads` / `--disable-action-types` | off / empty | Relevant action-head likelihoods; explicit action-type restrictions are stored in the checkpoint |
| `--init-weights` / `--critic-warmup-iters` | none / 0 | Weight-only initialization; optional critic-only warmup with a separate value trunk |
| `--start-mode` | fresh | Alternative archive/PLR/reuse starts are experimental and must be identified in the run record |

`--resume` restores weights, optimizer, reward-normalizer state and step count, subject to layout compatibility checks. `--init-weights` starts a new optimization run; its explicit 0.6/0.7 → 0.8/0.9 branch expands the action head from 77 to 78 entries when the other model settings match. An existing `ckpt_latest.pt` in `--out` takes precedence, so use a fresh output directory for a new experiment.

The 0.8 and 0.9 layouts match, but loading still requires compatible network arguments and checkpoint metadata; layout compatibility does not guarantee identical game behavior or evaluation scores. Training constructs the environment from the current CLI, so resuming weights/optimizer does not automatically restore all environment flags.

`make_env` forwards `endless` and `smart_tarot` only to the `pyo3` / `RustBatchEnv` path; the `pyo3-pyreward` and gRPC routes, and the `core_env.BalatroEnv` Gymnasium constructor, do not expose the same feature combination. `fast_ppo --eval` uses the CLI or saved checkpoint's Endless/smart-tarot flags. For published metrics, use `eval_compare.py` for standard-mode evaluation (it restores saved smart-tarot/action restrictions), and [`eval_endless.py`](../scripts/eval_endless.py) for explicit Endless reach/score evaluation.

### `train.sh` (original gRPC + SB3 path)

```bash
./train.sh 4 --timesteps 1000000              # 4 environments
./train.sh 120 --timesteps 10000000           # 120 environments
./train.sh 4 --timesteps 1000000 --checkpoint 10   # 10 checkpoints instead of 5
./train.sh 4 --timesteps 1000000 --no-tensorboard --no-checkpoint
```

The first argument is the number of environments. The script starts one Rust engine on port 50051 (all environments share it through gRPC sessions), starts TensorBoard on http://localhost:6006, and runs **one** `train_sb3` process with `--batch-env --net-arch 512 512 256 --batch-size 512 --n-steps 512 --n-epochs 3`; any other arguments are passed through and override these. `--checkpoint N` sets the *number* of checkpoints (default 5, spread evenly and aligned to rollouts) — it is not a path. Logs and checkpoints go to `python-env/logs/run_YYYYMMDD_HHMMSS/` (`model*`). Ctrl+C stops everything. `--profile-every`, `--py-profile-every` and `--grpc-profile-every` enable profiling.

### `train_sb3.py` (original path, manual)

```bash
cargo run --release --manifest-path rust-engine/Cargo.toml  # terminal 1: server
# From the repository root in terminal 2:
PYTHONPATH=python-env/src python -m joker_env.train_sb3 --n-envs 8 --batch-env \
  --timesteps 100000 --checkpoint python-env/models/ppo --tensorboard-log python-env/logs/ppo
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--timesteps` | 50000 | Total training steps |
| `--checkpoint` | — | Model save path |
| `--resume` | — | Checkpoint to resume from |
| `--save-interval` | 25000 | Checkpoint interval |
| `--n-envs` | 1 | Parallel environments |
| `--batch-env` | off | Use `JokerBatchVecEnv` (one batched gRPC call per step) |
| `--n-steps` | 512 | Rollout length per env |
| `--batch-size` | 256 | Minibatch size |
| `--learning-rate` | 3e-4 | Learning rate |
| `--ent-coef` | 0.06 | Entropy coefficient |
| `--gamma` | 0.95 | Discount factor |
| `--gae-lambda` | 0.92 | GAE lambda |
| `--n-epochs` | 3 | PPO epochs per rollout |
| `--clip-range-vf` | 0.2 | Value function clip range |
| `--target-kl` | 0.02 | Early stopping KL threshold |
| `--net-arch` | 128 128 | MLP hidden layers |
| `--seed` | — | Random seed |

Full list: `python -m joker_env.train_sb3 --help`. Each saved checkpoint is also logged to `python-env/experiments/checkpoints.jsonl`; `python scripts/checkpoint_report.py --tail 10` summarises it.

## Project structure

```
joker-guide/
├── rust-engine/
│   ├── src/
│   │   ├── main.rs              # gRPC server (joker_env binary)
│   │   ├── reward.rs            # Rust port of reward.py (used by joker_core)
│   │   ├── game/                # rules: cards, poker hands, jokers, blinds, shop, packs, obs_schema.rs, ...
│   │   └── service/             # state, step, observation (full + compact), action mask, info,
│   │                            #   invariant / regression / integration tests
│   ├── py/                      # joker_core: PyO3 extension (in-process batched engine)
│   ├── golden/                  # golden results: poker hands, scoring (from the game's code), reward
│   └── examples/                # step_profile, hand_bench, rng_cost micro-benchmarks; joker_table_dump, shop_pool_audit
├── python-env/
│   ├── src/joker_env/
│   │   ├── fast_ppo.py          # fast PPO trainer (PyO3 / gRPC backends, CUDA Graphs, FP16)
│   │   ├── reward.py            # reward (v10.1) + RewardConfig
│   │   ├── core_env.py          # Gymnasium env on the in-process engine (JokerGuide/Balatro-v0)
│   │   ├── env.py               # Gymnasium wrapper (gRPC)
│   │   ├── obs_schema.py        # observation layout, generated from Rust (scripts/gen_obs_schema.py)
│   │   ├── obs_layout.py        # offsets, Dict groups, action heads derived from it
│   │   ├── encoder.py           # SchemaEncoder (full and compact observations)
│   │   ├── batch_vec_env.py     # batched gRPC VecEnv for SB3
│   │   ├── client.py            # gRPC client
│   │   ├── train_sb3.py         # SB3 MaskablePPO training
│   │   ├── callbacks.py         # SB3 callbacks (metrics, entropy schedule)
│   │   └── proto/               # generated gRPC code
│   └── tests/                   # reward, Rust-reward parity, regression properties, state machines, fast_ppo parity, ...
├── configs/reward/              # reward configs shared by Rust and Python
├── proto/joker_guide.proto      # gRPC protocol
├── scripts/                     # setup, proto generation, eval_compare, evaluate, benchmarks, parity checks, profiling
├── notebooks/                   # Colab notebook (+ generator)
├── docs/                        # EVALUATION (protocol), AUDIT_FULL (rule audit vs. game 1.0.1o), STATE_MACHINE_AUDIT,
│                                #   MUTATION_TESTING, EXPERIMENTS_2026-12 (speed + ablations), FIDELITY_AUDIT, history/
├── results/                     # one small JSON summary per finished training run
├── data/                        # game reference data (JSON)
└── train.sh                     # gRPC + SB3 training launcher
```

## Testing

```bash
# Rust tests (unit, audit areas A-O, invariants I1-I22, property tests B1-B12, state-machine table,
# observation spec, reward golden, compact-obs, hand classifier oracles)
cargo test --release --lib --manifest-path rust-engine/Cargo.toml
# 3,000-game invariant hunt (prints counterexamples, if any)
HUNT_GAMES=3000 cargo test --release --lib --manifest-path rust-engine/Cargo.toml invariant_hunt -- --ignored --nocapture
# Kani proofs K1-K5 (requires `cargo install kani-verifier && cargo kani setup`)
(cd rust-engine && cargo kani --lib)

# Python tests (reward, P1-P10 on the Python AND Rust reward, parity tests, Gymnasium env, deck/stake options).
# Needs joker_core installed; the 4 gRPC<->PyO3 parity tests also need the server binary (cargo build --release).
PYTHONPATH=python-env/src pytest python-env/tests/
```

Both suites run on pushes to main and on pull requests (`.github/workflows/ci.yml`); version tags `v*` build `joker_core` wheels for Linux, macOS and Windows (`.github/workflows/wheels.yml`).

GPU-only checks live in `scripts/`: `gpu_graph_parity.py` (CUDA graph vs eager), `epoch_graph_compiled_parity.py`, and the benchmarks `env_throughput.py`, `gpu_microbench.py`, `update_profile.py`.

## Proto regeneration

After changing `proto/joker_guide.proto` (update the Rust and Python sides together):

```bash
./scripts/gen_proto.sh
```
