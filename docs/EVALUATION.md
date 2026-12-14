# Evaluation protocol (JG-Eval v1)

JG-Eval records a policy's performance in the Joker Guide simulator. The baseline setup and the published release evaluations use different episode counts and action-selection modes; every result must state which setup it used. The raw JSON's `episodes` field is the authoritative denominator.

## Baseline setup

| Item | Value |
|------|-------|
| Deck / stake | **Red Deck, White Stake** (`--deck red --stake white`) |
| Requested games / environments | **1,000 / 100**, giving exactly 10 completed games from each environment |
| Evaluation seed | `--seed 20261211`; per-environment game streams are derived from this seed |
| Policy | Stochastic sampling by default; `torch.manual_seed` is set to the evaluation seed. State explicitly when using `--deterministic`. |
| Episode cap | 1,500 steps (`MAX_STEPS`); a capped game counts as not won |

Evaluation seeds must be recorded separately from training seeds. A different root seed provides an additional evaluation stream; it does not by itself prove absence of memorization or establish independent training reproducibility. Keep checkpoint-selection seeds separate from final reporting seeds when making a generalization claim.

```bash
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast runs/<name>/ckpt_latest.pt \
  --episodes 1000 --n-envs 100 --seed 20261211 \
  --deck red --stake white > eval.json
```

The deck and stake otherwise default to the checkpoint's training settings. Save the exact command, code commit, checkpoint hash and device with the output.

## Actual episode counts and published release results

`collect_episodes` in [fast_ppo.py](../python-env/src/joker_env/fast_ppo.py) gives each environment the same quota:

```text
games_per_environment = ceil(requested_episodes / n_envs)
actual_episodes = games_per_environment * n_envs
```

For example, requesting 1,000 episodes with 256 environments produces **1,024** completed games. This avoids selecting only the fastest-finishing episodes. It also means that a requested count cannot be substituted for the returned count.

| Published policy | Deterministic evaluation streams | Actual games | Wins | Pooled win rate |
|---|---|---:|---:|---:|
| Engine 0.7.0, `v070_s3_polish_200M/ckpt_100007936.pt` | 20261211, 42, 999999, 7777777 | 4 × 1,024 = **4,096** | **2,793** | **68.1884765625%** |
| Engine 0.8.0, `v080_boss_arch6_200M/ckpt_200015872.pt` | 20261211, 42, 999999, 7777777 | 4 × 1,024 = **4,096** | **2,854** | **69.677734375%** |

Sources: [0.7 raw results](../results/2026-12-13_v070_stage2_stage3.json) and [0.8 raw results](../results/2026-12-14_v080_release.json), `generalization_multiseed`. The stochastic evaluations in those objects are additional runs and are excluded from the deterministic pooled totals. The earlier labels "4,000 games" and "69.65%" for Engine 0.8 are superseded by the counts above. Average the unrounded counts/rates, then round for display.

An explicit 1,024-game deterministic evaluation can be run as follows after installing the matching engine and downloading its checkpoint:

```bash
PYTHONPATH=python-env/src python scripts/eval_compare.py \
  --fast <matching-engine-checkpoint.pt> \
  --episodes 1024 --n-envs 256 --seed 20261211 \
  --deck red --stake white --deterministic > eval-1024.json
```

This command makes the sample count and batching explicit. The archived [Engine 0.8 evaluation script](https://huggingface.co/Soane/joker-guide-checkpoints/blob/5336360fb26573343978084466a6daa59595b00b/v080_release/run_v080.sh) used `--episodes 1000 --n-envs 256`, including the four-seed evaluation. Both the archived command and the explicit `1024 / 256` example allocate four games to each environment and therefore collect 1,024 games. Match the engine, checkpoint, seed, action-selection mode and device as well when reproducing a result; equal episode counts alone do not guarantee identical percentages. See [the 0.8 release guide](RELEASE_0.8.0.md) for pinned engine/weight references.

## Reading and reporting results

### Engine 0.9 published evaluations

The [0.9 release records](../results/2026-12-14_v090_release.json) contain **1,000 actual games per ordinary-mode evaluation stream**. The White 150M, Red Gold 200M and Plasma Gold 100M policies each have five deterministic streams (`1000001`, `20260707`, `7777777`, `9999999`, `20261211`):

| Policy | Wins / actual games | Pooled win rate |
|---|---:|---:|
| White Smart-Tarot, 150M | 3,438 / 5,000 | 68.76% |
| Red Gold transfer, 200M | 41 / 5,000 | 0.82% |
| Plasma Gold transfer, 100M | 43 / 5,000 | 0.86% |
| Red Gold from scratch, 150M (only four streams) | 4 / 4,000 | 0.10% |

The canonical `20261211` results have already been merged into `generalization_audits`; do not add the separate [canonical archive](https://huggingface.co/Soane/joker-guide-checkpoints/blob/b29cf66f246d995dae158726c34365e0677635ab/v090_release/evals/canonical_20261211_evals.json) a second time. White's `1000001` result is 702/1,000 deterministic and 688/1,000 stochastic; `20261211` is 686/1,000 and 661/1,000, respectively. These are distinct evaluations, not interchangeable benchmark labels.

The new [0.9 reproduction examples](RELEASE_0.9.0.md) explicitly use `--episodes 1000 --n-envs 100` for ordinary mode and `--episodes 1024 --n-envs 256` for Endless Mode. Those settings match the recorded sample counts and current source defaults. The archived 0.9 JSON does not record every historical `n_envs` argument, so the defaults are not proof of the original invocation. Checkpoint arguments restore Smart-Tarot and action restrictions; do not add unsupported flags to `eval_compare.py`.

### JSON output

`eval_compare.py` writes JSON to standard output. `fast.win_rate` is a fraction, such as `0.008` for **0.8%**, and `fast.episodes` is the actual number of games. Parse JSON fields; do not search for a percent sign or silently turn a missing field into zero.

```python
import json

with open("eval.json", encoding="utf-8") as f:
    result = json.load(f)
metrics = result["fast"]
print(f"{metrics['win_rate']:.4%} over {metrics['episodes']} games")
```

Report these items together:

1. Wins, actual episodes, **win rate and Wilson 95% confidence interval** (`win_rate`, `win_rate_ci95`).
2. Mean Ante and the shares reaching Ante ≥ 2 / ≥ 3.
3. Engine version and commit, checkpoint path/hash and training step count.
4. Deck, stake, standard/endless mode, deterministic/stochastic actions, evaluation seed, environment count and step cap.
5. Training seed, number of independent training runs, and whether evaluation data were used to select the checkpoint.

Mean return depends on the reward configuration. Compare it only under a shared reward definition. To investigate failure stages and Boss hazards, use [diagnose_losses.py](../scripts/diagnose_losses.py) and record its own actual episode count and setup.

[results/index.csv](../results/index.csv) is a generated navigation table. Its episode count uses a record's explicit `episodes` value when available; the protocol-name fallback is only for legacy records without that field. Other legacy index fields can be incomplete: `artifacts_saved=no` can mean the source lacks an `artifacts` metadata field, and empty deck/stake fields can result from settings being recorded per point rather than in `common`. Check the raw record and the Hub file inventory before interpreting those fields as evidence that artifacts or settings are absent.

## Endless Mode

[eval_endless.py](../scripts/eval_endless.py) reports reached Ante, reach rates, and hand/run scores. Its default 1,000 requested episodes with 256 environments also yields **1,024** games. The [published 0.8 Endless results](../results/2026-12-14_endless_v080.json) contain 1,024 games per policy. Reaching an Ante is distinct from clearing it; a highest-scoring hand is distinct from a whole-run score. Report those quantities with their exact checkpoint and denominator.

The [0.9 Endless records](../results/2026-12-14_endless_v090.json) also contain 1,024 games per checkpoint. Red's highest recorded hand (14,889,985) belongs to 100M, while its highest Ante ≥ 11 reach rate (209/1,024) belongs to 250M. Plasma 250M reaches Ante 12, but the released 300M checkpoint's maximum is Ante 11. Summarizing several checkpoints requires naming each one; it must not create a fictional policy with all their best metrics.

## Comparing training methods

For a claim that one training method is better, train **at least 3 independent training seeds per method**, evaluate every trained policy with the same setup, and report per-training-seed results and uncertainty. Several evaluation streams for one trained policy measure game variation, not training-run variation. Wilson intervals for one policy's games do not include training-seed uncertainty. See Agarwal et al., [Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), for aggregate reporting methods.

Use paired game results when a comparison preserves a common seed mapping; verify the pairing instead of assuming that a shared root seed or sample count is sufficient. Checkpoint selection and repeated evaluation can make a selected maximum optimistic, so reserve independent final evaluation streams.

Cross-engine comparisons describe a change in the combined engine/policy system. Engine 0.7 changes `PLAY_BEST` and Joker ordering; Engine 0.8 adds `DISCARD_BEST` and changes the action mask from 77 to 78. Those comparisons do not isolate a PPO algorithm improvement. Keep engine, action assistance, reward, observation layout, budget and evaluation conditions fixed for a controlled comparison.

## Simulator scope and release status

All results above are **simulator** results. The rules were audited against Balatro 1.0.1o ([AUDIT_FULL.md](AUDIT_FULL.md)); live-game replay validation has not been completed. Report any future real-game validation separately.

The current published release is **Engine 0.9.0**, with versioned weights under `v090_release/`. Keep the earlier 0.6, 0.7 and 0.8 records with their matching engines and evaluation setups. A newer engine version or a higher selected seed result does not by itself establish an across-training-seed improvement.
