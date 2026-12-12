"""CUDA Graph 更新 / 推論 與 eager 版本的數值對拍（需 GPU）"""
import argparse
import copy

import torch

from joker_env.env import ACTION_MASK_SIZE, TOTAL_OBS_SIZE
from joker_env.fast_ppo import N_HEADS, ActorCritic, GraphedEpoch, GraphedPolicy, GraphedUpdate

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
act_g, lp_g, v_rollout = gp(o, mk)  # the graph's value output
with torch.no_grad():
    d, v_e = ref(o, mk)
    lp_e = d.log_prob_heads(act_g).sum(-1)
    v_g = ref.value(o)  # value-only 路徑必須和完整 forward 相同
print("inference: |logp| diff", (lp_g - lp_e).abs().max().item(), "|value| diff", (v_rollout - v_e).abs().max().item())
assert torch.equal(v_g, v_e), "value-only path differs from the full forward"
legal = torch.cat([mk, torch.zeros(1024, 1, dtype=torch.bool, device=dev)], 1)[:, ref.gather]
picked = legal.gather(-1, act_g.unsqueeze(-1)).squeeze(-1) | ~legal.any(-1)
assert bool(picked.all()), "graph sampled an illegal action"
from joker_env.fast_ppo import pack_actions_torch

assert torch.equal(gp.packed, pack_actions_torch(act_g)), "graph-captured packing differs"

# compiled inference graph: legal actions, and log-prob / value agree with the eager model
for amp in (False, True):
    ref.amp = amp
    gpc = GraphedPolicy(ref, 1024, False, dev, compile_fn=True)
    act_c, lp_c, v_c = gpc(o, mk)  # v_c = the compiled graph's own value output (feeds GAE in training)
    with torch.no_grad():
        d, v_e = ref(o, mk)
        lp_e = d.log_prob_heads(act_c).sum(-1)
        assert torch.equal(ref.value(o), v_e), "value-only path differs from the full forward"
    legal = torch.cat([mk, torch.zeros(1024, 1, dtype=torch.bool, device=dev)], 1)[:, ref.gather]
    assert bool((legal.gather(-1, act_c.unsqueeze(-1)).squeeze(-1) | ~legal.any(-1)).all()), "compiled graph: illegal action"
    assert torch.equal(gpc.packed, pack_actions_torch(act_c))
    dl, dv = (lp_c - lp_e).abs().max().item(), (v_c - v_e).abs().max().item()
    print(f"compiled inference amp={amp}: |logp| diff {dl:.2e} |value| diff {dv:.2e}")
    assert dl < 1e-3 and dv < 1e-2, (dl, dv)
    # 兩次 replay 的取樣必須不同（Gumbel 雜訊在 graph 內推進）
    act_c2 = gpc(o, mk)[0].clone()
    assert not torch.equal(act_c2, gpc(o, mk)[0]), "compiled graph reuses the same random numbers"
ref.amp = False

# whole-epoch graph vs per-minibatch graph: same permutations, 2 epochs × 2 minibatches
def rel(x, y):
    return max(((p1 - p2).norm() / (p2.norm() + 1e-12)).item() for p1, p2 in zip(x.parameters(), y.parameters()))


for amp, compiled in ((False, False), (True, False)):  # compiled: scripts/epoch_graph_compiled_parity.py（分行程）
    for tkl in (0.0, 1e-9):
        ae = argparse.Namespace(**{**vars(a), "target_kl": tkl, "n_envs": B, "n_steps": 1})
        m_u, m_ep = copy.deepcopy(ref), copy.deepcopy(ref)
        m_u.amp = m_ep.amp = amp
        o_u = torch.optim.Adam(m_u.parameters(), lr=3e-4, eps=1e-5, fused=True)
        o_ep = torch.optim.Adam(m_ep.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
        gu = GraphedUpdate(m_u, o_u, (obs, mask, act, logp, adv, ret, val), ae, dev, compile_loss=compiled)
        ge = GraphedEpoch(m_ep, o_ep, (obs, mask, act, logp, adv, ret, val), ae, dev, B // BS, compile_loss=compiled)
        gu.ent_coef.fill_(0.06)
        ge.ent_coef.fill_(0.06)
        before = copy.deepcopy(m_ep)
        n_ok_u, stop_u, stop_e = 0, False, False
        ge.reset_stats()
        for ep in range(2):
            perm = torch.randperm(B, device=dev)
            if not stop_u:
                for s_ in range(0, B, BS):
                    status, _ = gu.step(perm[s_ : s_ + BS])
                    if status == "early":
                        stop_u = True
                        break
                    n_ok_u += status == "ok"
            if not stop_e:
                stop_e, _, n_ok_e = ge.run_epoch(perm)
        r = rel(m_ep, m_u)
        print(f"epoch-graph amp={amp} compiled={compiled} target_kl={tkl}: rel param diff vs per-minibatch = {r:.3e}, "
              f"ok steps {n_ok_u} vs {n_ok_e:.0f}, early-stop {stop_u} vs {stop_e}")
        assert stop_u == stop_e and n_ok_u == round(n_ok_e), "early-stop / step count mismatch"
        if tkl > 0:
            assert stop_e, "tiny target_kl should early-stop"
        if tkl > 0 and n_ok_u == 0:  # 第一個 minibatch 就停：參數與 Adam step 計數都不能變
            assert rel(m_ep, before) == 0.0, "params changed although every step was skipped"
            assert all(float(st["step"]) == 0 for st in o_ep.state.values()), "Adam step counter advanced"
        if tkl == 0:
            assert r < (1e-5 if not amp else 1e-2), r
print("GRAPH_PARITY_OK")
