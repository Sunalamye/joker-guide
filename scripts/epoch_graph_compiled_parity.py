"""--compile-update 下，整個 epoch 的 CUDA Graph 與逐 minibatch Graph 對拍。

兩個 Inductor 編譯的 graph 放在同一行程會互相干擾（同一份編譯碼被兩個 CUDA Graph 私有記憶池共用），
訓練時只會有其中一個，所以這裡各跑一個子行程，用相同 seed 產生相同資料與排列，再比較參數。
"""
import argparse
import copy
import os
import subprocess
import sys

import torch


def run(mode: str, out: str) -> None:
    from joker_env.env import ACTION_MASK_SIZE, TOTAL_OBS_SIZE
    from joker_env.fast_ppo import ActorCritic, GraphedEpoch, GraphedUpdate

    dev = torch.device("cuda")
    torch.manual_seed(0)
    B, BS = 8192, 2048
    a = argparse.Namespace(batch_size=BS, relevant_heads=False, normalize_advantage=True, clip_range=0.2,
                           clip_range_vf=0.2, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.02, n_envs=B, n_steps=1)
    obs = (torch.rand(B, TOTAL_OBS_SIZE, device=dev) > 0.97).float()
    mask = torch.rand(B, ACTION_MASK_SIZE, device=dev) > 0.3
    m = ActorCritic([512, 512, 256]).to(dev)
    with torch.no_grad():
        d, v = m(obs, mask)
        act = d.sample()
        logp = d.log_prob_heads(act).sum(-1)
    adv, ret = torch.randn(B, device=dev), torch.randn(B, device=dev)
    m.amp = True
    bufs = (obs, mask, act, logp, adv, ret, v.clone())
    torch.manual_seed(1)
    perms = [torch.randperm(B, device=dev) for _ in range(3)]
    n_ok, stop = 0, False
    if mode == "u":
        opt = torch.optim.Adam(m.parameters(), lr=3e-4, eps=1e-5, fused=True)
        g = GraphedUpdate(m, opt, bufs, a, dev, compile_loss=True)
        g.ent_coef.fill_(0.06)
        for perm in perms:
            for s_ in range(0, B, BS):
                status, _ = g.step(perm[s_ : s_ + BS])
                if status == "early":
                    stop = True
                    break
                n_ok += status == "ok"
            if stop:
                break
    else:
        opt = torch.optim.Adam(m.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
        g = GraphedEpoch(m, opt, bufs, a, dev, B // BS, compile_loss=True)
        g.ent_coef.fill_(0.06)
        for perm in perms:
            stop, _, ok = g.run_epoch(perm)
            n_ok = round(ok)
            if stop:
                break
    torch.save({"params": [p.detach().cpu() for p in m.parameters()], "n_ok": n_ok, "stop": stop}, out)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run(sys.argv[1], sys.argv[2])
        sys.exit(0)
    for mode in ("u", "e"):
        subprocess.run([sys.executable, __file__, mode, f"/tmp/egc_{mode}.pt"], check=True, env=os.environ)
    u, e = torch.load("/tmp/egc_u.pt"), torch.load("/tmp/egc_e.pt")
    rel = max(((p - q).norm() / (q.norm() + 1e-12)).item() for p, q in zip(e["params"], u["params"]))
    print(f"compiled epoch-graph vs per-minibatch: rel param diff {rel:.3e}, ok steps {u['n_ok']} vs {e['n_ok']}, "
          f"early-stop {u['stop']} vs {e['stop']}")
    assert u["n_ok"] == e["n_ok"] and u["stop"] == e["stop"] and rel < 1e-2
    print("COMPILED_EPOCH_PARITY_OK")
