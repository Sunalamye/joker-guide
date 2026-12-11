"""Step 4：PPO 更新的牆在哪裡？

1. 單一 minibatch 更新（eager）的 CUDA kernel 依類別分解：GEMM / elementwise / reduction / index / optimizer
2. 每步耗時比較：CUDA Graph（現行）／ CUDA Graph 但不同步（量 192 次同步的成本）／ torch.compile 融合後再錄 Graph

    PYTHONPATH=python-env/src python scripts/update_profile.py
"""
import argparse
import time

import torch
from torch.profiler import ProfilerActivity, profile

from joker_env.env import ACTION_MASK_SIZE
from joker_env.fast_ppo import N_HEADS, ActorCritic, GraphedUpdate

dev = torch.device("cuda")
B, BS = 131072, 2048


def make(compact=True, amp=True):
    torch.manual_seed(0)
    m = ActorCritic([512, 512, 256], compact=compact).to(dev)
    m.amp = amp
    obs = torch.zeros(B, m.obs_dim, device=dev)
    # 合法的緊湊觀測：ID 欄位放小整數
    obs[:, :40] = torch.rand(B, 40, device=dev)
    mask = torch.rand(B, ACTION_MASK_SIZE, device=dev) > 0.3
    with torch.no_grad():
        d, v = m(obs[:4096], mask[:4096])
    act = torch.randint(0, 2, (B, N_HEADS), device=dev)
    act[:, 0] = torch.randint(0, 13, (B,), device=dev)
    logp = torch.randn(B, device=dev) * 0.1 - 5
    bufs = (obs, mask, act, logp, torch.randn(B, device=dev), torch.randn(B, device=dev), torch.randn(B, device=dev))
    opt = torch.optim.Adam(m.parameters(), lr=3e-4, eps=1e-5, fused=True)
    a = argparse.Namespace(batch_size=BS, relevant_heads=False, normalize_advantage=True, clip_range=0.2,
                           clip_range_vf=0.2, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.0)
    return m, opt, bufs, a


def bench(fn, n=192):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def categorize(name: str) -> str:
    n = name.lower()
    if "gemm" in n or "sgemm" in n or "hgemm" in n or "cutlass" in n or "turing" in n or "volta" in n or "s884" in n or "h884" in n:
        return "GEMM"
    if "adam" in n or "multi_tensor" in n:
        return "optimizer"
    if "index" in n or "gather" in n or "scatter" in n or "embedding" in n:
        return "index/gather"
    if "reduce" in n or "softmax" in n or "norm" in n or "sum" in n:
        return "reduction/softmax"
    return "elementwise/other"


def main():
    m, opt, bufs, a = make()
    gu = GraphedUpdate(m, opt, bufs, a, dev)
    gu.ent_coef.fill_(0.03)
    perm = torch.randperm(B, device=dev)

    def graphed_sync():
        gu.step(perm[:BS])

    def graphed_nosync():
        gu.idx.copy_(perm[:BS])
        gu.graph.replay()
        opt.step()

    print(f"graphed update, sync per minibatch : {bench(graphed_sync):.2f} ms")
    print(f"graphed update, no sync            : {bench(graphed_nosync):.2f} ms")
    print(f"graph replay only (fwd+bwd+clip)   : {bench(lambda: gu.graph.replay()):.2f} ms")
    print(f"fused Adam step only               : {bench(lambda: opt.step()):.2f} ms")

    # kernel 類別分解（graph replay 內的 kernel）
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            graphed_nosync()
        torch.cuda.synchronize()
    cats = {}
    for e in prof.key_averages():
        if e.device_type.name != "CUDA" and getattr(e, "self_device_time_total", 0) == 0:
            continue
        t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
        cats[categorize(e.key)] = cats.get(categorize(e.key), 0) + t
    tot = sum(cats.values()) or 1
    print("GPU time by kernel category (20 updates):")
    for k, v in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {k:20s} {v / 1000:8.2f} ms  {100 * v / tot:5.1f}%")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))

    try:
        m3, opt3, bufs3, a3 = make()
        gu3 = GraphedUpdate(m3, opt3, bufs3, a3, dev, compile_loss=True)
        gu3.ent_coef.fill_(0.03)
        print(f"compiled FULL loss block + graph, sync : {bench(lambda: gu3.step(perm[:BS])):.2f} ms")
        print(f"compiled FULL loss block + graph, nosync: {bench(lambda: (gu3.idx.copy_(perm[:BS]), gu3.graph.replay(), opt3.step())):.2f} ms")
        with profile(activities=[ProfilerActivity.CUDA]) as prof3:
            for _ in range(20):
                gu3.idx.copy_(perm[:BS])
                gu3.graph.replay()
                opt3.step()
            torch.cuda.synchronize()
        rows = []
        for e in prof3.key_averages():
            t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
            if t > 0:
                rows.append((t, e.count, e.key))
        tot3 = sum(r[0] for r in rows) or 1
        print(f"compiled update: GPU kernel time per minibatch {tot3 / 20 / 1000:.3f} ms; top kernels:")
        for t, c, k in sorted(rows, reverse=True)[:25]:
            print(f"  {100 * t / tot3:5.1f}%  {t / 20:8.1f} us/mb  x{c // 20:<3d} {k[:110]}")
    except Exception as e:  # noqa: BLE001
        print("compiled full loss failed:", type(e).__name__, str(e)[:400])
    # torch.compile 融合後再錄 graph
    try:
        m2, opt2, bufs2, a2 = make()
        m2.encoder = torch.compile(m2.encoder, mode="max-autotune-no-cudagraphs", dynamic=False)
        m2.pi_net = torch.compile(m2.pi_net, mode="max-autotune-no-cudagraphs", dynamic=False)
        m2.vf_net = torch.compile(m2.vf_net, mode="max-autotune-no-cudagraphs", dynamic=False)
        gu2 = GraphedUpdate(m2, opt2, bufs2, a2, dev)
        gu2.ent_coef.fill_(0.03)
        print(f"compiled (encoder+MLP) + graph, sync : {bench(lambda: gu2.step(perm[:BS])):.2f} ms")
    except Exception as e:  # noqa: BLE001
        print("torch.compile variant failed:", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    main()
