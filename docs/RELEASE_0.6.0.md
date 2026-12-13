# Engine 0.6.0 release record

The engine change [PR #48](https://github.com/Sunalamye/joker-guide/pull/48) is merged into main at `44afc2db947e86861e979d3d0714a3bf5259768b`. Training source: `687f4976e334a84903ba15accb86bf2dbcdb8907`; subsequent PR changes before merge were docs, results, and recovery scripts. CI passed on PR head `fe4b1e7fb7ad068b8b33d32888ba63a1e51d08dc`.

## Best recorded run

| Setting | Value |
|---|---|
| Policy | `v060_silu_2x256_1B` |
| Engine | 0.6.0 |
| Network | SiLU, 256 × 2, 1,079,001 parameters |
| Training | 1,000,013,824 steps, seed 0, Colab L4 |
| Speed | 274,482 env-steps/s (final recorded SPS); 3,706 s wall time |
| Evaluation | JG-Eval v1, 1,000 games, Red Deck / White Stake, evaluation seed 20261211 |
| Win rate | 197/1,000 (19.7%, Wilson 95% CI 17.35–22.28%) |
| Mean ante | 6.069 |
| Ante ≥ 2 / ≥ 3 | 94.0% / 89.6% |

[Learning curve JSON](../results/2026-12-13_v060_silu_2x256_1B.json) · [Behavior report](BEHAVIOR_V060_1B.md) · [Raw 51-run recovery record](../results/2026-12-13_colab_recovery.json).

![Recorded engine 0.6 learning curve](figures/progress_v060_1B.svg)

## Load the strongest policy

The [Hub recovery snapshot](https://huggingface.co/Soane/joker-guide-checkpoints/tree/main/recovery/v060_silu_2x256_1B) contains all tensors and the complete optimizer checkpoint in verified fragments. The scripts verify per-fragment SHA-256, then reconstruct locally. No pickle is loaded for inference. The Hub root `config.json` still uses 0.4.0 for backwards compatibility; it is not the latest policy.

```bash
git clone https://github.com/Sunalamye/joker-guide.git
cd joker-guide
git checkout 44afc2db947e86861e979d3d0714a3bf5259768b
pip install maturin huggingface_hub safetensors
pip install -e ./python-env
(cd rust-engine/py && maturin build --release -o /tmp/jg060-wheels)
pip install /tmp/jg060-wheels/joker_core-*.whl
python scripts/recover_v060_policy.py --output v060.safetensors
````

```python
from safetensors.torch import load_file
from joker_env.fast_ppo import ActorCritic
model = ActorCritic.from_checkpoint_args(
    {"net_arch": [256, 256], "activation": "silu", "shared_trunk": False},
    compact=True,
)
model.load_state_dict(load_file("v060.safetensors"), strict=True)
model.eval()
# model(obs, mask): compact observation (N, 608), action mask (N, 77)
````

The same network construction, strict weight load, and one environment step were independently smoke-tested against the original 0.6 L4 checkout and local safetensors: 18 tensors, 1,079,001 parameters, observation (2,608), mask (2,77). A fresh Hub download attempt in this session timed out; the earlier read-back verification is recorded in the recovery manifest and PR.

To evaluate or resume from the complete checkpoint, use the trusted published fragments and verify the hash before loading the PyTorch pickle:

```bash
python scripts/recover_v060_checkpoint.py --output ckpt_1000013824.pt
sha256sum ckpt_1000013824.pt
# expected: 79793fa96ab1c74d26804e0a1d02a8e9db362ae7c57b9d6661c097f5991158ed
PYTHONPATH=python-env/src python scripts/eval_compare.py --fast ckpt_1000013824.pt --episodes 1000 --deck red --stake white --seed 20261211
````

## Screening records (0.6 only)

20 recorded runs in the recovered raw data. Final evaluation point per configuration, not a controlled multi-seed comparison. Retain all failed/weak runs. The 1B runs are not directly comparable to 100M runs.

| Configuration | GPU | Steps | Mean ante | Win rate | Status |
|---|---|---:|---:|---:|---|
| `v060_ds_silu_net2x256` | T4 | 100,007,936 | 5.249 | 7.9% | recorded complete |
| `v060_silu_net2x256` | T4 | 100,007,936 | 5.130 | 7.9% | recorded complete |
| `v060_deepsets` | T4 | 100,007,936 | 5.169 | 7.7% | recorded complete |
| `v060_fix_deepsets` | T4 | 100,007,936 | 5.201 | 6.8% | recorded complete |
| `v060_net2x256` | L4 | 100,007,936 | 4.911 | 5.0% | recorded complete |
| `v060_silu` | L4 | 100,007,936 | 5.000 | 4.7% | recorded complete |
| `v060_minimal_arch30_s1` | T4 | 100,007,936 | 4.644 | 4.5% | recorded complete |
| `v060_net2x128` | L4 | 100,007,936 | 4.877 | 4.1% | recorded complete |
| `v060_base` | L4 | 100,007,936 | 4.568 | 3.9% | recorded complete |
| `v060_fix_sil` | T4 | 100,007,936 | 4.195 | 3.6% | recorded complete |
| `v060_fix_levels30` | T4 | 100,007,936 | 4.462 | 3.1% | recorded complete |
| `v060_fix` | L4 | 100,007,936 | 4.489 | 3.0% | recorded complete |
| `v060_minimal_arch30` | T4 | 100,007,936 | 4.580 | 2.9% | recorded complete |
| `v060_fix_arch30_sil` | L4 | 100,007,936 | 4.017 | 2.8% | recorded complete |
| `v060_nomacro` | T4 | 100,007,936 | 4.669 | 2.3% | recorded complete |
| `v060_fix_arch30` | L4 | 100,007,936 | 4.324 | 2.1% | recorded complete |
| `v060_pbrs_arch30` | T4 | 100,007,936 | 3.205 | 0.6% | recorded complete |
| `v060_pbrs` | L4 | 100,007,936 | 1.380 | 0.0% | recorded complete |
| `v060_silu_2x256_1B` | L4 | 1,000,013,824 | 6.069 | 19.7% | recorded complete |
| `v060_silu_1B` | L4 | 1,000,013,824 | 5.720 | 16.3% | recorded complete |

Full evaluations, run completion flags, archive metadata, and available hashes are in the raw recovery record. Training checkpoints and logs for the remaining screening runs still need complete remote archival. The original L4/T4 artifacts must be retained until verified upload; don't shut down the runtimes merely because the engine PR is merged.

## Limits

Simulator only; no live game validation. Single training seed for the best policy. Cross-engine observations and actions differ, so the improvement is descriptive rather than a controlled causal comparison. Full conventional safetensors/checkpoint publication and all training archives are pending; the recovery path is usable and the old default remains intact.
