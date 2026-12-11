"""GPU 層微基準：推論與 PPO 更新在不同設定下的耗時（含 torch.profiler 摘要）

    PYTHONPATH=python-env/src python scripts/gpu_microbench.py --n-envs 1024
"""
import argparse
import time

import torch

from joker_env.env import ACTION_MASK_SIZE, TOTAL_OBS_SIZE
from joker_env.fast_ppo import N_HEADS, ActorCritic


def fake_batch(n, dev):
    obs = (torch.rand(n, TOTAL_OBS_SIZE, device=dev) > 0.97).float()
    mask = torch.rand(n, ACTION_MASK_SIZE, device=dev) > 0.3
    return obs, mask


def time_cuda(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-envs", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    obs, mask = fake_batch(a.n_envs, dev)
    mobs, mmask = fake_batch(a.batch, dev)
    acts = torch.randint(0, 2, (a.batch, N_HEADS), device=dev)
    print(f"n_envs={a.n_envs} minibatch={a.batch}")
    for amp in (False, True):
        model = ActorCritic([512, 512, 256]).to(dev)
        model.amp = amp
        opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5, fused=True)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)

        @torch.no_grad()
        def infer():
            d, v = model(obs, mask)
            return d.sample(), v

        def update():
            d, v = model(mobs, mmask)
            lp = d.log_prob_heads(acts).sum(-1)
            loss = -(lp * torch.randn_like(lp)).mean() + (v ** 2).mean() - 0.01 * d.entropy_heads().sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(opt)
            scaler.update()

        tag = "fp16" if amp else "fp32"
        print(f"[{tag}] inference {time_cuda(infer):.2f} ms / batch of {a.n_envs}")
        print(f"[{tag}] update    {time_cuda(update, iters=30):.2f} ms / grad step of {a.batch}")
        if amp:
            g = torch.cuda.CUDAGraph()
            static_obs, static_mask = obs.clone(), mask.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    d, v = model(static_obs, static_mask)
                    out = d.sample()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g), torch.no_grad():
                d, v = model(static_obs, static_mask)
                static_out = (d.sample(), v)
            print(f"[fp16+cudagraph] inference {time_cuda(g.replay):.2f} ms / batch of {a.n_envs}")
    # profiler: top kernels of one fp16 update
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            update()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))


if __name__ == "__main__":
    main()
