"""學習效率對拍（紅線 #4）：同一個環境、同一組 seed、同一個獎勵，評估 SB3 checkpoint 與 fast_ppo checkpoint

    PYTHONPATH=python-env/src python scripts/eval_compare.py --sb3 runs/sb3/model_3145728.zip \
        --fast runs/fast/ckpt_3145728.pt --episodes 1000
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from joker_env.env import _split_observation
from joker_env.fast_ppo import (
    ActorCritic,
    RustBatchEnv,
    collect_episodes,
    check_engine_compatible,
    engine_version,
    layout_fingerprint,
)


def wilson(k: int, n: int, z: float = 1.96):
    """二項比例的 Wilson 95% 信賴區間（勝率很低或很高時比常態近似可靠）"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar's binomial test p-value for discordant pairs (b=base win/new lose, c=base lose/new win)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 2^{-n} in log-space for numerical stability
    log2n = n * math.log(2.0)
    tail = sum(
        math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2n
        )
        for i in range(k + 1)
    )
    return float(min(1.0, 2.0 * tail))


def crn_paired_compare(new_eps, base_eps, n_boot: int = 5000, seed: int = 20261214):
    """Common Random Numbers (CRN) paired bootstrap 95% CI + exact McNemar's test.
    Aligns episodes strictly by explicit initial RNG `seed` so episode completion order never corrupts pairing.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    base_by_seed = _index_episodes(base_eps)
    new_by_seed = _index_episodes(new_eps)
    if base_by_seed and new_by_seed:
        if base_by_seed.keys() != new_by_seed.keys():
            raise ValueError(
                "Paired evaluation requires exactly the same seed panel; missing or extra episodes are not dropped"
            )
        common_seeds = sorted(base_by_seed)
        nw = np.array([1.0 if new_by_seed[s]["win"] else 0.0 for s in common_seeds])
        bw = np.array([1.0 if base_by_seed[s]["win"] else 0.0 for s in common_seeds])
        na = np.array([float(new_by_seed[s]["ante"]) for s in common_seeds])
        ba = np.array([float(base_by_seed[s]["ante"]) for s in common_seeds])
        n = len(common_seeds)
        seed_aligned = True
    else:
        raise ValueError(
            "Both --save-per-ep files must include explicit per-episode 'seed' IDs for valid CRN pairing."
        )
    dw = nw - bw
    da = na - ba
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_dw = dw[idx].mean(axis=1)
    boot_da = da[idx].mean(axis=1)
    b = int(((bw == 1.0) & (nw == 0.0)).sum())  # base won, new lost
    c = int(((bw == 0.0) & (nw == 1.0)).sum())  # base lost, new won
    return {
        "n_paired": n,
        "seed_aligned": seed_aligned,
        "panel_sha256": _panel_hash(common_seeds),
        "uncertainty_scope": "paired game seeds for these fixed checkpoints; not training-seed uncertainty",
        "delta_win_rate": float(dw.mean()),
        "delta_win_rate_ci95": [
            float(np.percentile(boot_dw, 2.5)),
            float(np.percentile(boot_dw, 97.5)),
        ],
        "delta_mean_ante": float(da.mean()),
        "delta_mean_ante_ci95": [
            float(np.percentile(boot_da, 2.5)),
            float(np.percentile(boot_da, 97.5)),
        ],
        "mcnemar_base_only_wins": b,
        "mcnemar_new_only_wins": c,
        "mcnemar_exact_p": mcnemar_exact_p(b, c),
    }


def _seed_id(value):
    # A JSON floating-point seed may already have lost bits in another client.
    # Accept exact legacy integers and canonical decimal strings only.
    if isinstance(value, bool) or not isinstance(value, (str, int, np.integer)):
        raise ValueError(
            "Episode seed must be an exact integer or decimal string, never a float"
        )
    if isinstance(value, str) and (
        not value.isascii() or not value.isdecimal() or value.startswith("0")
    ):
        raise ValueError(
            "Episode seed strings must be canonical positive decimal integers"
        )
    result = int(value)
    if not 0 < result < 2**64:
        raise ValueError("Episode seed must fit a positive uint64")
    return result


def _index_episodes(episodes):
    indexed = {}
    for row in episodes:
        if "seed" not in row:
            raise ValueError("Every episode needs an explicit seed ID")
        seed = _seed_id(row["seed"])
        if seed in indexed:
            raise ValueError(f"Duplicate episode seed: {seed}")
        if not isinstance(row.get("win"), (bool, np.bool_)) or not math.isfinite(
            float(row.get("ante", float("nan")))
        ):
            raise ValueError("Every episode needs a boolean win and a finite ante")
        indexed[seed] = row
    return indexed


def _panel_hash(seeds):
    payload = json.dumps(
        [str(_seed_id(s)) for s in sorted(map(_seed_id, seeds))], separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _make_eval_seeds(base_seed: int, episodes: int):
    """Generate distinct positive 62-bit seeds, preserving the legacy draw sequence."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    rng = np.random.default_rng(base_seed)
    seeds = list(
        dict.fromkeys(int(x) for x in rng.integers(1, (1 << 62), size=episodes))
    )
    seen = set(seeds)
    while len(seeds) < episodes:
        candidate = int(rng.integers(1, (1 << 62)))
        if candidate not in seen:
            seeds.append(candidate)
            seen.add(candidate)
    return seeds


def _collect_exact_seeded_episodes(env: RustBatchEnv, policy_fn, ep_seeds):
    """Run exact per-episode seeds in fixed batches of `env.n`, recording only the first completion of each seed.
    Guarantees 100% seed-aligned CRN evaluation independent of completion order or auto_forced step counts.
    """
    n_envs = env.n
    if not ep_seeds or n_envs < 1:
        raise ValueError(
            "A nonempty seed panel and positive environment count are required"
        )
    ep_seeds = [_seed_id(s) for s in ep_seeds]
    if len(ep_seeds) != len(set(ep_seeds)):
        raise ValueError("Evaluation seed panel contains duplicates")
    ordered = []
    for start in range(0, len(ep_seeds), n_envs):
        batch = ep_seeds[start : start + n_envs]
        pad_n = n_envs - len(batch)
        reset_seeds = batch + [batch[-1]] * pad_n
        obs, mask = env.reset(seeds=reset_seeds)
        done_slots = {}
        while len(done_slots) < len(batch):
            obs, mask, _, _, _, finished, _ = env.step(policy_fn(obs, mask))
            for r in finished:
                slot = int(r["env"])
                if slot < len(batch) and slot not in done_slots:
                    done_slots[slot] = {
                        "seed": str(batch[slot]),
                        "ante": int(r["ante"]),
                        "win": bool(r["win"]),
                        "ret": float(r["ret"]),
                        "len": int(r["len"]),
                    }
        for slot in range(len(batch)):
            ordered.append(done_slots[slot])
    return ordered


def run(
    policy_fn,
    episodes: int,
    n_envs: int,
    seed: int,
    compact: bool = False,
    deck: str = "red",
    stake: str = "white",
    disable_types=(),
    smart_tarot: bool = False,
    auto_forced: bool = False,
    return_per_ep: bool = False,
    exact_crn: bool = False,
):
    env = RustBatchEnv(
        n_envs,
        seed=seed,
        compact=compact,
        deck=deck,
        stake=stake,
        disable_types=disable_types,
        smart_tarot=smart_tarot,
        auto_forced=auto_forced,
    )
    if exact_crn or return_per_ep:
        ep_seeds = _make_eval_seeds(seed, episodes)
        res = _collect_exact_seeded_episodes(env, policy_fn, ep_seeds)
    else:
        obs, mask = env.reset()

        def step_fn(obs, mask):
            obs, mask, _, _, _, finished, _ = env.step(policy_fn(obs, mask))
            return obs, mask, finished

        # 每個環境恰好 episodes/n_envs 局（舊版取「最先結束的 N 局」，偏向短局＝輸局；2026-12-11 前的數字用舊方法）
        res = collect_episodes(step_fn, obs, mask, episodes, n_envs)
    antes = np.array([r["ante"] for r in res])
    wins = int(sum(r["win"] for r in res))
    summary = {
        "deck": deck,
        "stake": stake,
        "episodes": len(res),
        "exact_crn": bool(exact_crn or return_per_ep),
        "mean_return": float(np.mean([r["ret"] for r in res])),
        "mean_ante": float(antes.mean()),
        "ante>=2": float((antes >= 2).mean()),
        "ante>=3": float((antes >= 3).mean()),
        "win_rate": float(np.mean([r["win"] for r in res])),
        "win_rate_ci95": wilson(wins, len(res)),
        "mean_len": float(np.mean([r["len"] for r in res])),
    }
    if return_per_ep:
        return summary, res
    return summary


def evaluation_protocol(ck_args, *, deck, stake, deterministic, n_envs, seed):
    """Shared frozen contract for the evaluator and the experiment runner."""
    if n_envs < 1 or not 0 <= seed < 2**64:
        raise ValueError("Evaluation requires n_envs > 0 and a uint64 sampling seed")
    from joker_env.training_contract import source_manifest

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    provenance = source_manifest(ck_args, dev)
    sources = {
        name: digest
        for name, digest in provenance["source_hashes"].items()
        if name.endswith(("fast_ppo.py", "encoder.py", "obs_schema.py"))
    }
    sources["scripts/eval_compare.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return {
        "engine_version": engine_version(),
        "layout_fingerprint": layout_fingerprint(),
        "deck": deck,
        "stake": stake,
        "deterministic": bool(deterministic),
        "n_envs": n_envs,
        "sampling_seed": str(seed),
        "inference_precision": "fp32",
        "tf32": False,
        "endless": False,
        "disable_action_types": sorted(set(ck_args.get("disable_action_types") or ())),
        "smart_tarot": bool(ck_args.get("smart_tarot", False)),
        "auto_forced": bool(ck_args.get("auto_forced", False)),
        "native_extension_hashes": provenance["native_extension_hashes"],
        "evaluation_source_hashes": sources,
        "torch": str(torch.__version__),
        "device": str(dev),
        "gpu": provenance["gpu"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sb3")
    ap.add_argument("--fast")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--n-envs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument(
        "--deck",
        default=None,
        help="牌組（預設：fast checkpoint 訓練時的設定，否則 standard）",
    )
    ap.add_argument(
        "--stake",
        default=None,
        help="難度（預設：fast checkpoint 訓練時的設定，否則 white）",
    )
    ap.add_argument(
        "--save-per-ep", default=None, help="0.10：儲存逐局結果 JSON 供 CRN 配對檢定"
    )
    ap.add_argument(
        "--compare-to",
        default=None,
        help="0.10：與另一份 --save-per-ep JSON 做 CRN 配對 Bootstrap + McNemar 檢定",
    )
    a = ap.parse_args()
    if (
        not (a.sb3 or a.fast)
        or a.episodes < 1
        or a.n_envs < 1
        or not 0 <= a.seed < 2**64
    ):
        ap.error(
            "Provide a checkpoint, positive episode/environment counts and a uint64 seed"
        )
    if (a.save_per_ep or a.compare_to) and not a.fast:
        ap.error("--save-per-ep / --compare-to currently require --fast")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_bytes = Path(a.fast).read_bytes() if a.fast else None
    checkpoint_hash = (
        hashlib.sha256(checkpoint_bytes).hexdigest()
        if checkpoint_bytes is not None
        else None
    )
    ck = (
        torch.load(io.BytesIO(checkpoint_bytes), map_location=dev, weights_only=False)
        if checkpoint_bytes is not None
        else None
    )
    # 兩個策略必須在同一個牌組 / 難度上比較：先決定一次，sb3 與 fast 共用
    ck_args = ck["args"] if ck else {}
    deck = a.deck or ck_args.get("deck") or "red"
    stake = a.stake or ck_args.get("stake") or "white"
    protocol = evaluation_protocol(
        ck_args,
        deck=deck,
        stake=stake,
        deterministic=a.deterministic,
        n_envs=a.n_envs,
        seed=a.seed,
    )
    need_per_ep = bool(a.save_per_ep or a.compare_to or (a.sb3 and a.fast))
    environment_options = dict(
        deck=deck,
        stake=stake,
        disable_types=ck_args.get("disable_action_types") or (),
        smart_tarot=bool(ck_args.get("smart_tarot", False)),
        auto_forced=bool(ck_args.get("auto_forced", False)),
    )
    torch.manual_seed(a.seed)  # 策略取樣也固定 seed，重跑同一個 checkpoint 得到相同數字
    out = {}
    if a.sb3:
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(a.sb3, device=dev)

        def sb3_policy(obs, mask):
            dicts = [_split_observation(o) for o in obs]
            batch = {k: np.stack([d[k] for d in dicts]) for k in dicts[0]}
            act, _ = model.predict(
                batch, action_masks=mask, deterministic=a.deterministic
            )
            return np.asarray(act)

        sb3_result = run(
            sb3_policy,
            a.episodes,
            a.n_envs,
            a.seed,
            return_per_ep=need_per_ep,
            **environment_options,
        )
        if need_per_ep:
            out["sb3"], sb3_episodes = sb3_result
        else:
            out["sb3"] = sb3_result
        torch.manual_seed(a.seed)
    if a.fast:
        check_engine_compatible(ck, str(a.fast))
        compact = bool(ck["args"].get("compact_obs", False))
        m = ActorCritic.from_checkpoint_args(ck["args"], compact).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()

        @torch.no_grad()
        def fast_policy(obs, mask):
            d, _ = m(
                torch.as_tensor(obs, device=dev), torch.as_tensor(mask, device=dev)
            )
            return (d.mode() if a.deterministic else d.sample()).cpu().numpy()

        res = run(
            fast_policy,
            a.episodes,
            a.n_envs,
            a.seed,
            compact=compact,
            deck=deck,
            stake=stake,
            disable_types=ck["args"].get("disable_action_types") or (),
            smart_tarot=bool(ck["args"].get("smart_tarot", False)),
            auto_forced=bool(ck["args"].get("auto_forced", False)),
            return_per_ep=need_per_ep,
        )
        if need_per_ep:
            out["fast"], per_ep = res
            if a.sb3:
                out["crn_paired_vs_sb3"] = crn_paired_compare(per_ep, sb3_episodes)
            payload = {
                "schema_version": 2,
                "seed": str(a.seed),
                "n_envs": a.n_envs,
                "deck": deck,
                "stake": stake,
                "protocol": protocol,
                "panel_sha256": _panel_hash(r["seed"] for r in per_ep),
                "checkpoint_sha256": checkpoint_hash,
                "episodes": per_ep,
            }
            if a.save_per_ep:
                with open(a.save_per_ep, "w") as f:
                    json.dump(payload, f, allow_nan=False)
            if a.compare_to:
                with open(a.compare_to) as f:
                    base_data = json.load(f)
                if base_data.get("protocol") != protocol:
                    raise ValueError(
                        "Evaluation protocol differs or is missing; re-evaluate both checkpoints with the same 0.11 protocol"
                    )
                out["crn_paired_vs_base"] = crn_paired_compare(
                    per_ep, base_data["episodes"]
                )
        else:
            out["fast"] = res
    out["engine_version"] = engine_version()  # 評估時的引擎規則版本
    if a.fast:
        out["checkpoint_engine_version"] = ck.get(
            "engine_version", "unknown (before 0.2.0)"
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
