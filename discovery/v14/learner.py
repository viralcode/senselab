"""Unlabeled experience adapters. No class count, label or evaluation query enters fit."""

import torch
from torch.nn import functional as F


def cos(x, y):
    return x @ y.transpose(-1, -2)


def geometry(a, b):
    # Equal weights in cosine space, with a separate center for each view.
    means = [x.mean(1, keepdim=True) for x in (a, b)]

    def transform(x, y):
        u, v = [F.normalize(z - m, dim=-1) for z, m in zip((x, y), means)]
        return u, v, torch.cat([u, v], -1) * (2**-0.5)

    return transform


def preferences(s):
    n = s.shape[-1]
    diag = torch.eye(n, dtype=torch.bool, device=s.device)
    off = s.masked_fill(diag, 0)
    mu = off.sum(-1, keepdim=True) / (n - 1)
    sd = (
        (off - mu).square().masked_fill(diag, 0).sum(-1, keepdim=True) / (n - 1)
    ).sqrt()
    logits = (s - mu) / sd.clamp(min=0.04)
    return (logits * 1.6).masked_fill(diag, -1e4).softmax(-1)


def targets(u, v):
    # Favor peers selected in both views and in both directions.
    g = preferences(cos(u, u)) * preferences(cos(v, v))
    w = (g * g.transpose(-1, -2)).clamp_min(0).pow(0.25)
    return w / w.sum(-1, keepdim=True).clamp(min=1e-8)


def output(x, w, b):
    return F.normalize(torch.tanh(x * w + b), dim=-1)


def objective(z, p, detach=False):
    diag = torch.eye(z.shape[1], dtype=torch.bool, device=z.device)
    other = z.detach() if detach else z
    logits = (cos(z, other) / 0.16).masked_fill(diag, -1e4)
    return -(p * logits.log_softmax(-1)).sum()


def fit(x, p, mode="reciprocal", steps=5, rate=0.022):
    # w and b have separate rows per observation and are reset for each new task.
    if mode == "fixed":
        return x
    if mode == "smooth":
        return F.normalize(0.75 * x + 0.25 * (p @ x), dim=-1)
    if mode == "shuffled":
        p = p.roll(1, 1).roll(1, 2)
    cut = mode == "stop"
    if mode not in ["reciprocal", "shuffled", "stop"]:
        raise ValueError(mode)
    w = torch.ones_like(x, requires_grad=True)
    b = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        z = output(x, w, b)
        # The doubled outgoing-only update controls for losing one derivative path.
        loss = objective(z, p, detach=cut) * (2 if cut else 1)
        loss += 0.6 * ((w - 1).square() + b.square()).sum()
        dw, db = torch.autograd.grad(loss, (w, b))
        with torch.no_grad():
            w -= rate * dw
            b -= rate * db
    return output(x, w.detach(), b.detach())


def partition(s):
    """Average linkage with an episode-relative cutoff, never a prescribed number of groups."""
    import numpy as np
    from scipy.cluster.hierarchy import linkage, fcluster

    vals = s[np.triu_indices(len(s), 1)].astype(np.float64)
    cutoff = vals.mean() + 0.65 * vals.std()
    tree = linkage(np.maximum(0, 1 - vals), method="average")
    return fcluster(tree, t=max(0, 1 - cutoff), criterion="distance")
