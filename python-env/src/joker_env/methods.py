"""Optional training methods for fast_ppo (2026-12 method screening).

Each method is off by default; with every flag at its default the trainer runs exactly as before.
They were added to test, on the same engine and budget, the methods proposed in the external analyses
recorded in docs/EXPERIMENTS_2026-12.md ("尚未測試的候選方法"). Results: docs/RESEARCH_LOG.md.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# value targets: symlog, HL-Gauss, PopArt
# ---------------------------------------------------------------------------
def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


class HLGauss:
    """Classification value head (Imani & White 2018; Farebrother et al. 2024): the target is a Gaussian
    histogram over fixed bins. The bins are placed in symlog space so that a few bins cover large returns."""

    def __init__(self, n_bins: int = 51, lo: float = -6.0, hi: float = 6.0, sigma_ratio: float = 0.75):
        self.n_bins, self.lo, self.hi = n_bins, lo, hi
        self.width = (hi - lo) / n_bins
        self.sigma = sigma_ratio * self.width
        self.edges = torch.linspace(lo, hi, n_bins + 1)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2

    def to(self, dev: torch.device) -> "HLGauss":
        self.edges = self.edges.to(dev)
        self.centers = self.centers.to(dev)
        return self

    def target(self, y: torch.Tensor) -> torch.Tensor:
        """(B,) real-scale returns -> (B, n_bins) probabilities"""
        z = symlog(y).clamp(self.lo + 1e-4, self.hi - 1e-4).unsqueeze(-1)
        cdf = torch.special.erf((self.edges - z) / (math.sqrt(2.0) * self.sigma))
        p = cdf[..., 1:] - cdf[..., :-1]
        return p / p.sum(-1, keepdim=True).clamp_min(1e-8)

    def value(self, logits: torch.Tensor) -> torch.Tensor:
        return symexp((torch.softmax(logits.float(), -1) * self.centers).sum(-1))


class PopArt(nn.Module):
    """Adaptive target normalisation that preserves outputs (van Hasselt et al. 2016). The value head predicts
    the normalised return; mean / std are updated once per iteration and the head is rescaled in place."""

    def __init__(self, beta: float = 3e-3):
        super().__init__()
        self.beta = beta
        self.register_buffer("mu", torch.zeros(()))
        self.register_buffer("nu", torch.ones(()))  # second moment

    @property
    def sigma(self) -> torch.Tensor:
        return (self.nu - self.mu ** 2).clamp_min(1e-4).sqrt()

    @torch.no_grad()
    def update(self, returns: torch.Tensor, head: nn.Linear) -> None:
        old_mu, old_sigma = self.mu.clone(), self.sigma.clone()
        self.mu.mul_(1 - self.beta).add_(self.beta * returns.mean())
        self.nu.mul_(1 - self.beta).add_(self.beta * (returns ** 2).mean())
        new_sigma = self.sigma
        head.weight.mul_(old_sigma / new_sigma)
        head.bias.mul_(old_sigma).add_(old_mu - self.mu).div_(new_sigma)


# ---------------------------------------------------------------------------
# minibatch construction: stratified by stage, importance subsampling by advantage, DPP-like diversity
# ---------------------------------------------------------------------------
def stratified_perm(key: torch.Tensor) -> torch.Tensor:
    """A random permutation in which every group of `key` is spread evenly over the whole order, so each
    contiguous minibatch holds every group (here: game stage) in proportion (stratified sampling)."""
    n = key.numel()
    rnd = torch.rand(n, device=key.device)
    # integer group ids 0, 1, 2, ... (keys such as the stage column step by 0.25): spacing 2 > the noise range 1,
    # so the sort keeps every group contiguous and random inside
    _, gid = torch.unique(key, return_inverse=True)
    order = torch.argsort(gid.float() * 2.0 + rnd)
    k_sorted = key[order]
    _, counts = torch.unique_consecutive(k_sorted, return_counts=True)
    starts = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    rank = torch.arange(n, device=key.device) - starts
    size = torch.repeat_interleave(counts, counts)
    pos = (rank.float() + torch.rand(n, device=key.device)) / size.float()
    return order[torch.argsort(pos)]


def importance_subsample(adv: torch.Tensor, frac: float, floor: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Keep `frac` of the samples, drawn without replacement with probability ~ |adv| + floor * mean|adv|;
    return the indices and weights 1 / (N p) normalised to mean 1 (an approximate inverse-probability weight)."""
    n = adv.numel()
    k = int(n * frac)
    score = adv.abs()
    p = score + floor * score.mean() + 1e-8
    p = p / p.sum()
    idx = torch.multinomial(p, k, replacement=False)
    w = 1.0 / (n * p[idx])
    return idx, w / w.mean()


def diverse_minibatch_perm(feat: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Cheap stand-in for DPP minibatch selection: k-means++-style seeding is too slow at 32k samples, so each
    minibatch takes one sample from each of `batch_size` buckets of a random projection of the features
    (repulsive sampling: samples in one minibatch are spread over feature space)."""
    n = feat.shape[0]
    proj = feat.float() @ torch.randn(feat.shape[1], device=feat.device)
    order = torch.argsort(proj)  # neighbours in projection are similar
    n_mb = n // batch_size
    grid = order[: n_mb * batch_size].view(batch_size, n_mb)  # row = bucket of similar samples
    shuffled = torch.argsort(torch.rand(batch_size, n_mb, device=feat.device), dim=1)
    grid = torch.gather(grid, 1, shuffled)
    return grid.t().reshape(-1)  # minibatch j = column j: one sample per bucket


# ---------------------------------------------------------------------------
# self-imitation and elite cloning
# ---------------------------------------------------------------------------
class SILBuffer:
    """Self-Imitation Learning (Oh et al. 2018), on-GPU: keeps the transitions whose return beat the value
    estimate (positive advantage) and replays them with loss -log pi * (R - V)+ + 0.5 (R - V)+^2."""

    def __init__(self, capacity: int, obs_dim: int, mask_dim: int, n_heads: int, dev: torch.device):
        self.cap = capacity
        self.obs = torch.zeros((capacity, obs_dim), device=dev)
        self.mask = torch.zeros((capacity, mask_dim), dtype=torch.bool, device=dev)
        self.act = torch.zeros((capacity, n_heads), dtype=torch.long, device=dev)
        self.ret = torch.zeros(capacity, device=dev)
        self.n = 0
        self.ptr = 0

    def add(self, obs, mask, act, ret, score: torch.Tensor, max_add: int) -> int:
        keep = torch.nonzero(score > 0).squeeze(-1)
        if keep.numel() == 0:
            return 0
        if keep.numel() > max_add:
            keep = keep[torch.topk(score[keep], max_add).indices]
        m = keep.numel()
        pos = (torch.arange(m, device=keep.device) + self.ptr) % self.cap
        self.obs[pos], self.mask[pos], self.act[pos], self.ret[pos] = obs[keep], mask[keep], act[keep], ret[keep]
        self.ptr = (self.ptr + m) % self.cap
        self.n = min(self.cap, self.n + m)
        return m

    def sample(self, k: int):
        idx = torch.randint(0, self.n, (k,), device=self.obs.device)
        return self.obs[idx], self.mask[idx], self.act[idx], self.ret[idx]


# ---------------------------------------------------------------------------
# quasi-Monte Carlo sampling noise
# ---------------------------------------------------------------------------
def sobol_table(n: int, dim: int, dev: torch.device, seed: int = 0) -> torch.Tensor:
    """(n, dim) scrambled Sobol points; each rollout step adds one random shift mod 1 (Cranley-Patterson
    rotation), so the n environments' Gumbel noise is stratified instead of i.i.d."""
    if dim > 21201:
        raise ValueError("Sobol dimension limit")
    eng = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed)
    return eng.draw(n).to(dev)


def activation(name: str) -> nn.Module:
    return {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}[name]()


def ess_fraction(log_ratio: torch.Tensor) -> torch.Tensor:
    """Kish effective sample size of the importance ratios, as a fraction of the minibatch"""
    w = log_ratio.detach().exp()
    return w.sum() ** 2 / (w.numel() * (w ** 2).sum()).clamp_min(1e-12)


def quantile_scale(returns_abs: torch.Tensor, q: float) -> float:
    return float(torch.quantile(returns_abs.float(), q))


_ = Optional  # typing re-export guard
