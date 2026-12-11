"""CUDA Graph 更新 / 推論 與 eager 版本的數值對拍（需 GPU）"""
import argparse
import copy

import torch

from joker_env.env import ACTION_MASK_SIZE, TOTAL_OBS_SIZE
from joker_env.fast_ppo import N_HEADS, ActorCritic, GraphedPolicy, GraphedUpdate

dev = torch.device("cuda")
torch.manual_seed(0)
B, BS = 4096, 2048
a = argparse.Namespace(batch_size=BS, relevant_heads=False, normalize_advantage=True, clip_range=0.2,
                       clip_range_vf=0.2, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.0)
obs = (torch.rand(B, TOTAL_OBS_SIZE, device=dev) > 0.97).float()
mask = torch.rand(B, ACTION_MASK_SIZE, device=dev) > 0.3
ref = ActorCritic([512, 512, 256]).to(dev)
with torch.no_grad():
    d, v = ref(obs, mask)
    act = d.sample()
    logp = d.log_prob_heads(act).sum(-1)
adv, ret, val = torch.randn(B, device=dev), torch.randn(B, device=dev), v.clone()
for amp, compiled in ((False, False), (True, False), (True, True)):
    m_e, m_g = copy.deepcopy(ref), copy.deepcopy(ref)
    m_e.amp = m_g.amp = amp
    o_e = torch.optim.Adam(m_e.parameters(), lr=3e-4, eps=1e-5, fused=True)
    o_g = torch.optim.Adam(m_g.parameters(), lr=3e-4, eps=1e-5, fused=True)
    gu = GraphedUpdate(m_g, o_g, (obs, mask, act, logp, adv, ret, val), a, dev, compile_loss=compiled)
    gu.ent_coef.fill_(0.06)
    mb = torch.randperm(B, device=dev)[:BS]
    for _ in range(3):
        # eager reference (same math, FP32 loss; FP16 path scaled by the same fixed scale)
        dist, vv = m_e(obs[mb], mask[mb])
        nl = dist.log_prob_heads(act[mb]).sum(-1)
        ent = dist.entropy_heads().sum(-1).mean()
        lr = nl - logp[mb]
        r = lr.exp()
        ma = adv[mb]
        ma = (ma - ma.mean()) / (ma.std() + 1e-8)
        pg = torch.max(-ma * r, -ma * r.clamp(0.8, 1.2)).mean()
        vv = val[mb] + (vv - val[mb]).clamp(-0.2, 0.2)
        loss = pg + 0.5 * ((ret[mb] - vv) ** 2).mean() - 0.06 * ent
        o_e.zero_grad(set_to_none=True)
        (loss * gu.scale_value).backward()
        for p in m_e.parameters():
            p.grad.mul_(1.0 / gu.scale_value)
        torch.nn.utils.clip_grad_norm_(m_e.parameters(), 0.5)
        o_e.step()
        status, out = gu.step(mb)
        assert status == "ok", status
    diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_e.parameters(), m_g.parameters()))
    print(f"update amp={amp} compiled={compiled}: max |param_eager - param_graph| after 3 steps = {diff:.3e}")
    assert diff < (1e-5 if not amp else 1e-3), diff
# inference graph vs eager (deterministic mode)
gp = GraphedPolicy(ref, 1024, False, dev)
o, mk = obs[:1024], mask[:1024]
act_g, lp_g, v_g = gp(o, mk)
with torch.no_grad():
    d, v_e = ref(o, mk)
    lp_e = d.log_prob_heads(act_g).sum(-1)
print("inference: |logp| diff", (lp_g - lp_e).abs().max().item(), "|value| diff", (v_g - v_e).abs().max().item())
legal = torch.cat([mk, torch.zeros(1024, 1, dtype=torch.bool, device=dev)], 1)[:, ref.gather]
picked = legal.gather(-1, act_g.unsqueeze(-1)).squeeze(-1) | ~legal.any(-1)
assert bool(picked.all()), "graph sampled an illegal action"
from joker_env.fast_ppo import pack_actions_torch

assert torch.equal(gp.packed, pack_actions_torch(act_g)), "graph-captured packing differs"
print("GRAPH_PARITY_OK")
