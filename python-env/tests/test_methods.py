"""Training-method helpers (joker_env.methods) used by the 2026-12 method screening."""
import subprocess
import sys
from pathlib import Path

import torch

from joker_env import methods as M

ROOT = Path(__file__).resolve().parents[2]


def test_symlog_symexp_round_trip():
    x = torch.tensor([-1e4, -3.0, -0.5, 0.0, 0.5, 3.0, 1e4])
    assert torch.allclose(M.symexp(M.symlog(x)), x, rtol=1e-5)
    assert torch.equal(torch.sign(M.symlog(x)), torch.sign(x))


def test_hlgauss_target_is_a_distribution_centred_on_the_return():
    h = M.HLGauss()
    y = torch.tensor([-50.0, 0.0, 2.0, 30.0])
    p = h.target(y)
    assert p.shape == (4, h.n_bins)
    assert torch.allclose(p.sum(-1), torch.ones(4), atol=1e-5)
    # logits = log p recover the value (up to the bin width in symlog space)
    v = h.value(torch.log(p.clamp_min(1e-12)))
    assert torch.allclose(M.symlog(v), M.symlog(y), atol=h.width)


def test_popart_update_keeps_outputs_unchanged():
    torch.manual_seed(0)
    pa = M.PopArt(beta=0.5)
    head = torch.nn.Linear(4, 1)
    x = torch.randn(8, 4)
    before = head(x) * pa.sigma + pa.mu
    pa.update(torch.randn(64) * 10 + 3, head)
    after = head(x) * pa.sigma + pa.mu
    assert torch.allclose(before, after, atol=1e-4)


def test_stratified_perm_spreads_each_group_over_every_minibatch():
    """Regression (Codex #48): stage keys step by 0.25 and used to interleave in the sort."""
    torch.manual_seed(1)
    n, bs = 4096, 512
    key = torch.tensor([0.0, 0.25, 0.5, 0.75])[torch.randint(0, 4, (n,))]
    perm = M.stratified_perm(key)
    assert torch.equal(torch.sort(perm).values, torch.arange(n))
    share = torch.stack([(key == k).float().mean() for k in key.unique()])
    for s in range(0, n, bs):
        mb = key[perm[s:s + bs]]
        got = torch.stack([(mb == k).float().mean() for k in key.unique()])
        assert torch.allclose(got, share, atol=2.0 / bs + 1e-6), (s, got, share)


def test_importance_subsample_weights():
    torch.manual_seed(2)
    adv = torch.randn(1000)
    idx, w = M.importance_subsample(adv, 0.5)
    assert idx.numel() == 500 and idx.unique().numel() == 500
    assert abs(float(w.mean()) - 1.0) < 1e-5 and bool((w > 0).all())


def test_diverse_minibatch_perm_is_a_permutation_of_whole_minibatches():
    torch.manual_seed(3)
    feat = torch.randn(1024, 16)
    perm = M.diverse_minibatch_perm(feat, 128)
    assert torch.equal(torch.sort(perm).values, torch.arange(1024))


def test_sil_buffer_keeps_positive_advantages_only():
    buf = M.SILBuffer(8, 3, 2, 1, torch.device("cpu"))
    obs = torch.arange(12.0).view(4, 3)
    added = buf.add(obs, torch.ones(4, 2, dtype=torch.bool), torch.zeros(4, 1, dtype=torch.long),
                    torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([-1.0, 0.5, 0.0, 2.0]), max_add=10)
    assert added == 2 and buf.n == 2
    o, _, _, r = buf.sample(16)
    assert set(r.tolist()) <= {2.0, 4.0}


def test_ess_fraction_bounds():
    assert abs(float(M.ess_fraction(torch.zeros(10))) - 1.0) < 1e-6
    lr = torch.tensor([0.0] + [-30.0] * 9)
    assert float(M.ess_fraction(lr)) < 0.11


def test_minibatch_methods_are_rejected_off_the_graph_path():
    """Codex #48: the eager and --epoch-graph updates do not use make_perm, so these flags must not be accepted there."""
    out = subprocess.run(
        [sys.executable, "-m", "joker_env.fast_ppo", "--backend", "pyo3", "--n-envs", "8", "--n-steps", "8",
         "--timesteps", "64", "--batch-size", "32", "--compact-obs", "--stratify", "--out", "/tmp/_jg_reject"],
        capture_output=True, text=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT / "python-env" / "src"),
                                                     "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"},
        timeout=300,
    )
    assert out.returncode != 0 and "--cuda-graph" in out.stderr, out.stderr[-500:]
