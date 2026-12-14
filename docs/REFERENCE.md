# Reference

[繁體中文版本](REFERENCE.zh-TW.md) · [README](../README.md)

Everything that used to be on the front page: architecture, results by engine version, training speed, verification, observation and actions, rewards, training scripts, project structure, tests.

## Architecture

The game runs in a Rust engine; training runs in Python. There are two ways to connect them:

```
1) Fast path (recommended)                      2) gRPC path (original)
┌──────────────────────────────────────┐        ┌──────────────┐   gRPC   ┌───────────────────────┐
│ Python process                        │        │ Rust engine  │◄────────►│ Python                │
│  fast_ppo.py (PyTorch PPO, CUDA)      │        │ (joker_env   │          │  env.py / batch_vec_  │
│      ▲  zero-copy buffers             │        │  binary)     │          │  env.py (Gymnasium)   │
│      ▼                                │        │ game rules,  │          │  reward.py            │
│  joker_core (PyO3 extension)          │        │ action mask  │          │  train_sb3.py         │
│   Rust engine + Rust reward,          │        │ (reward = 0) │          │  (SB3 MaskablePPO)    │
│   rayon threads, GIL released         │        └──────────────┘          └───────────────────────┘
└──────────────────────────────────────┘
```

- **Rust engine** (`rust-engine/`): game rules, state, action validation, action masks. Built two ways: the `joker_env` gRPC server binary, and the `joker_core` Python extension (`rust-engine/py/`, PyO3) that runs the engine in-process.
- **Rewards**: `python-env/src/joker_env/reward.py` (used by the gRPC path) and `rust-engine/src/reward.rs` (used by `joker_core`) implement the same reward, kept bit-identical by parity tests. Terminal values and per-channel scales come from a shared JSON config (`configs/reward/*.json`).
- **Training**: `fast_ppo.py` (own PPO in PyTorch, MaskablePPO semantics, CUDA Graphs/FP16) or `train_sb3.py` (Stable-Baselines3 MaskablePPO).

## Results by engine version

- Training speed (engine 0.3.1): **about 130k env-steps/s end to end on a Colab T4**, about 178× the SB3 + gRPC baseline on the same machine (731 env-steps/s). Engine 0.2 reached 189k; 0.3 is slower because its observation and network input are 2.5× wider and its rules do more work per step (details below).
- **Latest engine 0.10.0** (`v0100_release/`, zero-alloc `write_action_mask_bool`, `step_env_info_fast`, `--auto-forced`, Grandmaster 1.0.1o legal rules, 40-bucket AMS, `--hazard-coef`, clamped `--dynamic-loss-scale` + hard `torch.isfinite` save gate, exact per-seed CRN, 53/53 core `cargo-mutants` killed, 437/437 Rust & 50/50 Python tests):
  - White Stake (`v010_white_red_mse_100M`): **70.40% all-time JG-Eval v1 single-seed peak** (`seed=9999999`, `mean_ante 7.388`), **68.54%** 5-seed 5,000-game mean (`mean_len 145.3`, -13.6% via `--auto-forced`), beating 51-bin HL-Gauss (`64.96%`) by **+3.58 pp** on Welford-bounded `terminal_focus` rewards.
  - Endless Mode 40-Bucket AMS: Red Deck (`v010_endless_red_ams_150M` @150M) reaches **`0.6%` Ante ≥ 12 (6× vs 0.9.0)** (`max_hand 9,378,281`); Plasma Deck (`v010_endless_plasma_ams_150M`) sets new Plasma records of **`5,499,025` max hand**, **`9.3%` Ante ≥ 11**, and **`592,208` P95**.
  - 5-Stage Plasma Curriculum & Architecture Audit: Black **14.20%** → Blue **15.00%** → Purple **4.00%** → Gold **0.70%** 5-seed mean (`mean_ante 4.74`); `DeepSets 512` reaches `0.00%` Gold, while 2-layer Pre-LN `Entity Self-Attention` (0.81M params) reaches `mean_ante 4.78` / `97.5%` Ante ≥ 2 in 5M scratch steps ([results/2026-12-14_v0100_release.json](../results/2026-12-14_v0100_release.json), [RELEASE_0.10.0.md](RELEASE_0.10.0.md)).
- **Engine 0.9.0** (`v090_release/`, `--smart-tarot` + `--endless` + 80/80 core `cargo-mutants` killed, 425/425 Rust tests):
  - White Stake (`v090_white_smart_tarot_200M` @150M): **70.2% JG-Eval v1 peak** (`seed=1000001`, `mean_ante 7.397`), **68.8% stochastic record** (+1.8 pp vs 0.8.0), **68.76%** 5-seed 5,000-game mean.
  - Endless Mode: Red Deck (`v090_endless_red_250M`) reaches **Ante 12**, **20.4% Ante ≥ 11** (2.5× 0.8.0), **14,889,985 max single-hand score** (@100M, **130.5M total**); Plasma Deck (`v090_endless_plasma_300M`) reaches **80.9% Ante ≥ 8**, **65.2% Ante ≥ 9**, and **Ante 12** (@250M, beating 28.8M Ante 11 Boss).
  - Gold Stake (hardest difficulty): Plasma (`v090_plasma_gold_terminal_100M`) **0.86%** 5-seed mean (**mean Ante 4.83**, **98.1% Ante ≥ 2**); Red (`v090_gold_terminal_200M`) **0.82%** 5-seed mean (peak **1.3%**, **mean Ante 4.45**) — **8.2×–8.6×** over 0.8.0's 0.1% stalled run ([results/2026-12-14_v090_release.json](../results/2026-12-14_v090_release.json), [RELEASE_0.9.0.md](RELEASE_0.9.0.md)).
- **Engine 0.8.0** (`v080_release/`, pruned `PLAY_BEST` + `DISCARD_BEST`, 272.3k FPS): **69.65% 4-seed 4,000-game deterministic mean** (peak **70.1%** on `seed=7777777`, **67.0%** stochastic); **40× faster from scratch** (**20.5%** @25M / **41.0%** @50M / **47.9%** @100M in 10 min); zero-shot Endless median Ante 10 / max Ante 11 / 4.43M hand ([results/2026-12-14_v080_release.json](../results/2026-12-14_v080_release.json), [RELEASE_0.8.0.md](RELEASE_0.8.0.md)).
- **Engine 0.7.0** (`v070_s3_polish_200M`: SiLU 256×2, Stage-2/3 terminal fine-tuning with `terminal_focus.json` and `γ=0.995 → 0.997` on top of Boss-legal smart `PLAY_BEST` + Amber-Acorn-safe Joker ordering): **mean ante 7.373, win rate 69.7% (95% CI 66.8–72.5%), 98.2% reach ante 2, 96.0% reach ante 3** on JG-Eval v1 deterministic (**68.19% mean across 4,000 unseen games** over 4 seeds; **65.3%** stochastic; [results/2026-12-13_v070_stage2_stage3.json](../results/2026-12-13_v070_stage2_stage3.json), [RELEASE_0.7.0.md](RELEASE_0.7.0.md)). On **unchanged engine 0.6.0**, Stage-2 fine-tuning (`s2_terminal_fresh`, 150M steps, ~9 min on Colab L4) reached **37.2% wins / mean ante 6.571** ([results/2026-12-13_stage2_v060.json](../results/2026-12-13_stage2_v060.json)).

  ![Boss hazard reduction from engine 0.6.0 1B to engine 0.7.0 champion](figures/boss_hazard_v070_champion.png)

- Engine 0.6.0 1B baseline (`v060_silu_2x256_1B`: SiLU 256×2, 2048 envs, batch 4096, one seed, ~62 minutes on one Colab L4 at 274k env-steps/s): **mean ante 6.069, win rate 19.7% (197/1,000, 95% CI 17.35–22.28%), 94.0% reach ante 2, 89.6% reach ante 3** ([results/2026-12-13_v060_silu_2x256_1B.json](../results/2026-12-13_v060_silu_2x256_1B.json), [RELEASE_0.6.0.md](RELEASE_0.6.0.md), [BEHAVIOR_V060_1B.md](BEHAVIOR_V060_1B.md)). A 3-layer 256×3 SiLU 1B run reached **16.3% wins / mean ante 5.720** ([results/2026-12-13_v060_silu_1B.json](../results/2026-12-13_v060_silu_1B.json)).

  ![Loss rate per boss blind for the engine 0.6.0 1B-step agent](figures/boss_hazard_v060_1B.png)

- Historical 1B baseline, engine 0.4.0 (512-512-256 tanh, 2048 envs, batch 4096, one seed, ~63 minutes on one Colab L4): **mean ante 5.01, win rate 5.8% (95% CI 4.5–7.4%), 90% of games reach ante 2** ([results/2026-12-12_v040_big_1B.json](../results/2026-12-12_v040_big_1B.json), [boss hazard plot](figures/boss_hazard_v040_1B.png)). Engine 0.5 also shows the boss rules on hand types (The Eye, The Mouth, The Ox), which cuts deaths at The Mouth from 50% to 36% (and further to 25.3% in 0.6.0 1B) without changing 100M mean ante ([results/2026-12-12_v050_boss_100M.json](../results/2026-12-12_v050_boss_100M.json)).

- Learning, engine 0.4.0 (JG-Eval v1, Red Deck / White Stake, 100M steps, default settings, 3 seeds): **mean ante 3.96–3.99, win rate 0.9–1.0%, 87% of games reach ante 2** ([results/2026-12-12_v040_hand_100M.json](../results/2026-12-12_v040_hand_100M.json)). The only change from 0.3.1 is three helper features per hand card (same-rank count, same-suit count, in the best hand); first-blind deaths fell from 34% to under 2%, and losses now come mostly from the boss blinds from ante 4 on. About 13 minutes of training on one T4.
- Learning, engine 0.3.1 (same protocol): mean ante 1.63–1.81, win rate 0–0.1%; seed 0 reaches ante 2 in 32% of games and ante 3 in 21% ([results/2026-12-12_v031_red_white_s0.json](../results/2026-12-12_v031_red_white_s0.json)). 34% of games end at the very first Small Blind: card selection, not the shop, is the bottleneck. All speed and ablation experiments: [docs/EXPERIMENTS_2026-12.md](EXPERIMENTS_2026-12.md). Engine 0.2 runs (before the audit) reached 0.6–1.9% and mean ante 1.5–1.85; the two are not comparable (the 0.3 rules, observation and actions are different).
- The game engine went through a state-machine audit and rule fixes (see [Correctness](#correctness-and-verification)). Win rates are reported with the fixed protocol in [docs/EVALUATION.md](EVALUATION.md) (Red Deck, White Stake, 1,000 held-out games, 95% CI). Every run, its settings and its evaluation are recorded in [docs/RESEARCH_LOG.md](RESEARCH_LOG.md) and [results/index.csv](../results/index.csv); to cite, see [CITATION.cff](../CITATION.cff). The trained checkpoints and training logs of these runs are on the Hugging Face Hub: [Soane/joker-guide-checkpoints](https://huggingface.co/Soane/joker-guide-checkpoints) (with `SHA256SUMS`).

## Training speed

### Engine 0.3.1 vs 0.2 (same machine, 2026-12-12)

Colab T4 High-RAM (4C/8T Xeon 2.0 GHz), the fast-path command from Quick start, 12M-step runs (the 100M run averaged 127k).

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

### Learning-efficiency parity

The speed-ups must not reduce learning per environment step compared with SB3's settings. Evaluation: `scripts/eval_compare.py`, 1,000 games on fixed seeds, every env contributes exactly 10 games (an earlier version took the first 1,000 games to finish, which over-weights short losing games; numbers from that version are not used here). Run-to-run variance is large (the same seed differs by up to ±0.5 return because GPU training is not bit-deterministic), so the comparison uses many seeds:

| Mean return (1,000 games) | SB3 geometry: 64 envs × 256 steps, FP32 | Fast config: 1024 × 16, FP16 + all optimizations¹ | Difference (95% CI) |
|---|---|---|---|
| 1M steps | −0.329 (6 seeds, sd 0.19) | −0.464 (8 seeds, sd 0.13) | −0.135 [−0.31, +0.04], p = 0.18 |
| 3M steps | +0.304 (9 seeds, sd 0.32) | **+0.378** (8 seeds, sd 0.20) | +0.075 [−0.18, +0.33], p = 0.57 |

¹ 2 of the 8 seeds ran without the two Inductor flags (`--compile-update`, `--compile-policy`), which change only floating-point rounding. SB3 itself (1 seed, 1M steps): −0.188. Same-geometry fast_ppo was also checked against SB3 at the level of the action distribution, encoder and reward normaliser (`test_fast_ppo_parity.py`). Very large rollouts (1024 × 128 = 131k samples per iteration) do learn more slowly per step, so the recommended configuration keeps 16k samples per iteration like SB3.

## Correctness and verification

- **Fidelity to the real game** ([docs/AUDIT_FULL.md](AUDIT_FULL.md)): engine 0.3.0 was audited item by item against the Balatro 1.0.1o game code (decks, stakes, blinds, all 28 bosses, cards, poker hands, scoring, all 150 jokers, consumables, shop, vouchers, packs, tags, probabilities, state machine, observation). 393 items, none left open (0.3.1 fixes one reward bug found while checking this README: free shop jokers and packs counted as failed purchases); scoring is checked against golden results produced by the game's own code (`scripts/oracle`). Results from earlier engine versions are not comparable.
- **State-machine audit** (`docs/STATE_MACHINE_AUDIT.md`): HSM-9..17 — boss revealed at ante start, observable-capacity caps, deadlock detection, SELECT lock (no infinite SELECT loops), MAX_STEPS (1,500) treated as truncation, shop shaping charged once, VecNormalize/entropy-schedule saved on resume. HSM-18..24 (engine 0.3) — consumable capacity synced when it changes, cards leave the hand at round end, consumable slots as one type, pack steps share the normal step tail, pack selections can be changed, mask type bits agree with their parameter heads, consumable use reported by return value.
- **Game-rule fixes**: Five of a Kind / Flush House / Flush Five were unreachable; The Serpent overfilled the hand; an illegal USE_CONSUMABLE cleared the selection; SELECT/DISCARD hand-type mismatch let a one-card discard earn reward.
- **Mutation testing** ([docs/MUTATION_TESTING.md](MUTATION_TESTING.md)): the 0.3 changes were mutation-tested (cargo-mutants, mutmut); every surviving mutant was either killed with a new test, removed by refactoring, or documented as equivalent. A phase-transition table and hidden-state lifecycle checks guard every state machine (`state_machine_audit.rs`).
- **Verification**: 22 engine invariants (I1–I22, random games over all decks/stakes), Kani proofs K1–K5, historical-bug property tests (Rust B1–B12, Python P1–P10 run against both the Python and the Rust reward), parity tests (gRPC↔PyO3, Python↔Rust reward bit-identical under every shipped reward config, SB3↔fast_ppo distribution/encoder/normalizer, CUDA graph↔eager, compact↔full observation lossless).
- Scoring engine is allocation-free (bitmask hand classifier). History: in engine 0.2 a Rust step went from 22.2 µs to 1.59 µs (best-hand evaluator 2.9 µs → 0.33 µs). Engine 0.3.1 on the Colab T4 High-RAM: rules 2.17 µs and full observation 8.24 µs per step on one core, best-hand evaluator 0.58 µs (`examples/step_profile`, `examples/hand_bench`).

## Environment

### Observation (engine 0.6: 4,343 dims; compact form: 608, of which 605 are used)

One table, `rust-engine/src/game/obs_schema.rs`, defines the layout (154 fields, each dense or an id). Python reads a generated copy (`python-env/src/joker_env/obs_schema.py`, checked in CI) and `joker_env.encoder.SchemaEncoder` encodes it: shared embeddings for joker, consumable and voucher ids, one-hot for small vocabularies.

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

The compact form (`--compact-obs`, fast path only) stores each id field as one integer (0 = empty) and decodes to the same features; a test checks that it is lossless.

### Actions

`MultiDiscrete` with 23 heads (action type, 12 card-select bits, blind, shop slot, sell joker, reroll, skip, use consumable, voucher slot, pack slot, pack card, sell consumable) and a **77-dim action mask** (engine 0.6 added `PLAY_BEST`):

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

PLAY and DISCARD act on the cards chosen with SELECT. A game is won by clearing the ante-8 boss (earlier with the Hieroglyph/Petroglyph vouchers); episodes are truncated at 1,500 steps.

### Game coverage

The 150 jokers, 28 boss blinds, 15 decks, 8 stakes, 32 vouchers, 24 tags, all tarot / planet / spectral cards and the booster packs of Balatro 1.0.1o.

## Reward system (v10.1)

The same reward is implemented in `python-env/src/joker_env/reward.py` and `rust-engine/src/reward.rs`. Changing reward *logic* means changing both (the parity tests fail otherwise); changing terminal values or channel scales only needs a config file.

| Event | Per-step range | Notes |
|-------|----------------|-------|
| Game win | +5.0 | `win_reward` in the config |
| Game loss | −2.0 + 1.5 × ante / 8 (−1.81 … −0.5) | `lose_base`, `lose_progress` |
| Ante progress | +0.44 … +2.44 | 0.12·a² + 0.08·a, plus milestones +0.3 / +0.4 / +0.5 / +0.8 on reaching ante 3 / 4 / 5 / 7 |
| Blind clear | +0.20 … +2.50 | base 0.20 / 0.30 / 1.30 (small / big / boss) + 0.02 per play left, × (1 + 0.2·(ante−1)), capped at 2.5 |
| Boss clear extra | +0.0 … +0.15 | difficulty bonus for hard bosses (Wall, Needle, Violet, ...) |
| Big blind cleared with money | +0.04 / +0.08 | $6+ / $10+ going into the boss |
| Play hand | ≈ −0.05 … +0.50 | progress toward the blind, hand-type bonus, efficiency, Joker contribution (≤ 0.08), score efficiency (≤ 0.06), build match; sum capped at 0.5 |
| Discard | −0.05 / −0.02, plus shaping | empty discard −0.05; first two discards in a row also get hand-improvement and potential-change shaping; from the third in a row −0.02 per extra discard |
| Buy Joker | ≈ −0.04 … +0.80 | phase-weighted, larger for the first Jokers; failed purchase −0.05 (success is read from `shop_item_bought`, so a free joker counts); a bought consumable or playing card is neither |
| Sell Joker | −0.50 … −0.02 | heavily penalised when few Jokers are held |
| Skip blind | −0.25 … +0.30 | tag value vs. opportunity cost (shop quality, Joker count, money) |
| Reroll | −0.15 … +0.05 | shop-quality aware; rerolls beyond the second in one shop visit are penalised increasingly |
| Use consumable | +0.09 … +0.22 | |
| Buy voucher / pack | voucher +0.02 … +0.19, pack +0.05 (free packs included) | failed purchase −0.05 / −0.03 |
| Cash out | money 0 … +0.175, Joker holding −0.08 … +0.08, synergy 0 … +0.08 | |
| Leaving the shop short of Jokers | −0.27 … 0 | charged once per shop visit |
| No-op PLAY/DISCARD, repeated SELECT | −0.03 | reward-hacking guard |

Notes:
- Shaping is not small next to the terminal reward: blind-clear and ante rewards over a full run add up to well over the +5.0 win reward.
- Shop quality (used by skip and reroll) is computed in Rust (`calculate_shop_quality`): rarity 40%, synergy 30%, cost efficiency 20%, special Jokers 10%.
- Joker contribution weights: xMult 0.5, mult 0.3, chips 0.2.

### Reward configs (`configs/reward/`)

| File | Content |
|------|---------|
| `default.json` | the reward as shipped: win +5.0, loss −2.0 + 1.5 × ante/8, every channel at 1.0 (identical to running without a config) |
| `e4_cap2.json` | win reward capped at +2.0, shaping unchanged |
| `minimal.json` | win +2.0; only terminal, blind-clear and ante-progress rewards; every other channel off |

Keys: `win_reward`, `lose_base`, `lose_progress`, and `scale` for `blind_clear`, `play`, `discard`, `shop`, `skip_blind`, `consumable`, `cash_out`, `ante_progress`, `joker_shortage`, `idle_penalty`, `boss_tiebreak`. Unknown keys are rejected. `fast_ppo` takes `--reward-config`; the gRPC/SB3 path reads the file named in the `JOKER_REWARD_CONFIG` environment variable.

## Training scripts

### `fast_ppo.py`

`python -m joker_env.fast_ppo --help` lists all options. Main ones:

| Option | Default | Description |
|--------|---------|-------------|
| `--backend` | `auto` | `pyo3` (in-process engine + Rust reward), `pyo3-pyreward` (in-process engine + Python reward), `grpc`; `auto` picks `pyo3` when `joker_core` is installed |
| `--n-envs` / `--n-steps` | 128 / 256 | recommended 1024 / 16 (16k samples per iteration) |
| `--batch-size` / `--n-epochs` | 4096 / 3 | recommended 2048 / 3 |
| `--net-arch` | 512 512 256 | MLP hidden layers |
| `--shared-trunk` | off | policy and value share one MLP (experimental; 31% faster, learns more slowly, see docs/EXPERIMENTS_2026-12.md) |
| `--gamma` / `--gae-lambda` | 0.99 / 0.95 | |
| `--ent-coef` → `--ent-final` | 0.06 → 0.025 | entropy schedule (continues correctly on resume) |
| `--target-kl` / `--clip-range-vf` | 0.02 / 0.2 | |
| `--cuda-graph`, `--amp`, `--compile-update`, `--compile-policy`, `--double-buffer`, `--compact-obs`, `--zero-copy` | off | speed options used in the table above (compact obs and zero-copy need `pyo3`) |
| `--epoch-graph`, `--dynamic-loss-scale` | off | optional: whole epoch incl. optimizer step in one CUDA graph (needs `--cuda-graph`); GradScaler-style dynamic loss scale for FP16 (clamped to `[1.0, 2^24]` in 0.10.0) |
| `--auto-forced`, `--hazard-coef` | off / 0.0 | engine 0.10.0: auto-advance single-legal-choice transitions (`CASH_OUT`, unskippable Boss `SELECT_BLIND`); PPG-detached 8-Ante right-censored survival hazard auxiliary head |
| `--save-per-ep`, `--compare-to` | — | `eval_compare.py` (0.10.0): save/load exact per-episode seed-aligned records for Paired Bootstrap 95% CI and exact two-sided McNemar's test |
| `--timing` | off | per-iteration timing breakdown |
| `--deck` / `--stake` | red / white | starting deck and stake by name (`red`, `blue`, ... / `white` ... `gold`); stored in the checkpoint; needs `pyo3` |
| `--reward-config` | none | reward config JSON |
| `--eval CKPT` | — | evaluation mode (`--episodes`, default 300) |

### `train.sh` (gRPC + SB3)

```bash
./train.sh 4 --timesteps 1000000              # 4 environments
./train.sh 120 --timesteps 10000000           # 120 environments
./train.sh 4 --timesteps 1000000 --checkpoint 10   # 10 checkpoints instead of 5
./train.sh 4 --timesteps 1000000 --no-tensorboard --no-checkpoint
```

The first argument is the number of environments. The script starts one Rust engine on port 50051 (all environments share it through gRPC sessions), starts TensorBoard on http://localhost:6006, and runs **one** `train_sb3` process with `--batch-env --net-arch 512 512 256 --batch-size 512 --n-steps 512 --n-epochs 3`; any other arguments are passed through and override these. `--checkpoint N` sets the *number* of checkpoints (default 5, spread evenly and aligned to rollouts) — it is not a path. Logs and checkpoints go to `python-env/logs/run_YYYYMMDD_HHMMSS/` (`model*`). Ctrl+C stops everything. `--profile-every`, `--py-profile-every` and `--grpc-profile-every` enable profiling.

### `train_sb3.py` (manual)

```bash
cd rust-engine && cargo run --release     # gRPC server on 127.0.0.1:50051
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
# Rust tests (382: unit, audit areas A-O, invariants I1-I22, property tests B1-B12, state-machine table,
# observation spec, reward golden, compact-obs, hand classifier oracles)
cd rust-engine && cargo test --release --lib
# 3,000-game invariant hunt (prints counterexamples, if any)
HUNT_GAMES=3000 cargo test --release --lib invariant_hunt -- --ignored --nocapture
# Kani proofs K1-K5 (requires `cargo install kani-verifier && cargo kani setup`)
cargo kani --lib

# Python tests (210: reward, P1-P10 on the Python AND Rust reward, parity tests, Gymnasium env, deck/stake options).
# Needs joker_core installed; the 4 gRPC<->PyO3 parity tests also need the server binary (cargo build --release).
cd python-env && PYTHONPATH=src pytest tests/
```

Both suites run on every push and pull request (`.github/workflows/ci.yml`); version tags `v*` build `joker_core` wheels for Linux, macOS and Windows (`.github/workflows/wheels.yml`).

GPU-only checks live in `scripts/`: `gpu_graph_parity.py` (CUDA graph vs eager), `epoch_graph_compiled_parity.py`, and the benchmarks `env_throughput.py`, `gpu_microbench.py`, `update_profile.py`.

## Proto regeneration

After changing `proto/joker_guide.proto` (update the Rust and Python sides together):

```bash
./scripts/gen_proto.sh
```
