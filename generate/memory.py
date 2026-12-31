"""Differentiable connected passage experts, trained on next-token log likelihood."""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from base import GROUP, HEAD, N, load


@torch.no_grad()
def likelihood(m, x):
    # Evaluate the observed word without allocating a full [time,vocabulary] matrix.
    y = x[:, 1:].flatten()
    h = m.states(x[:, :-1])
    row = torch.arange(len(y))
    groups = (y - HEAD) // GROUP
    rare = groups >= 0
    head = F.log_softmax(m.head(h), dim=1)
    lp = head[row, torch.where(rare, HEAD + groups, y)]
    g, ix = groups[rare].sort()
    z = m.proj(h[rare])[ix]
    sizes = torch.bincount(g, minlength=N).tolist()
    logits = torch.cat([s @ m.tail[j].T + m.bias[j] for j, s in enumerate(z.split(sizes))])
    lp[row[rare][ix]] += (
        F.log_softmax(logits, 1).gather(1, (y[rare][ix] % GROUP)[:, None]).flatten()
    )
    return lp


def cache_probs(checkpoint):
    m = load(checkpoint)
    for split in ("test", "train"):
        words = torch.tensor(np.load("tokens.npz")[split], dtype=torch.long)
        t = time.time()
        lp = torch.cat([likelihood(m, x) for x in words.split(128)])
        print(
            split,
            "LSTM perplexity",
            float(torch.exp(-lp.mean())),
            round(time.time() - t, 1),
            flush=True,
        )
        np.save("cache/" + split + "-lp.npy", lp.numpy())


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.shared = nn.Parameter(torch.randn(32) * 0.35)
        self.bias = nn.Parameter(torch.tensor(-1.5))
        self.local = nn.Embedding(n, 32, sparse=True)
        nn.init.normal_(self.local.weight, std=0.035)

    def gates(self, ids, f, mask, mix=0.35, width=4, local=True):
        params = self.shared + self.local(ids) if local else self.shared.expand(*ids.shape, 32)
        w = params[..., :28].reshape(*ids.shape, 4, 7)
        h = torch.tanh((w * f.unsqueeze(-2)).sum(-1))[..., :width]
        count = mask.sum(-1, keepdims=True).clamp_min(1)
        mean = (h * mask.unsqueeze(-1)).sum(-2) / count
        joined = (1 - mix) * h + mix * mean.unsqueeze(-2)
        logit = (joined * params[..., 28 : 28 + width]).sum(-1) + self.bias
        return logit.clamp(-10, 6).exp() * mask / count


def tensors(split):
    # Evaluation supplies a new final-model probability vector directly.
    pos = np.load("cache/" + split + "-pos.npy", mmap_mode="r")
    f = np.load("cache/" + split + "-features.npy", mmap_mode="r")
    base = np.load("cache/" + split + "-lp.npy") if split == "train" else None
    toks = np.load("tokens.npz")
    train = toks["train"].ravel()
    target = toks[split][:, 1:].reshape(-1)
    return pos, f, base, train, target


def batch(data, idx):
    p, f, base, train, target = data
    ids = p[idx]
    return (
        torch.from_numpy((ids // 64).clip(0).astype("int64")),
        torch.from_numpy(f[idx].astype("f") * 0.01),
        torch.from_numpy((ids >= 0).astype("f")),
        torch.from_numpy(train[ids + 1] == target[idx, None]),
        torch.from_numpy(base[idx]),
    )


def nll(gates, match, lp):
    return torch.log1p(gates.sum(-1)) - (lp.exp() + (gates * match).sum(-1)).log()


def fit(mode, epochs=3, limit=None):
    data = tensors("train")
    active = np.flatnonzero(data[0][:, 0] >= 0)
    torch.manual_seed(790)
    rng = np.random.default_rng(91)
    m = Network(len(data[3]) // 64)
    opt = torch.optim.Adam([m.shared, m.bias], lr=0.02)
    sparse = torch.optim.SGD(m.local.parameters(), lr=0.045)
    use = mode != "shared"
    mix = 0.0 if mode == "isolated" else 0.35
    for ep in range(epochs):
        start = time.monotonic()
        total = count = 0
        order = rng.permutation(active)[:limit]
        for s in range(0, len(order), 4096):
            ix = order[s : s + 4096]
            ids, f, mask, match, lp = batch(data, ix)
            gates = m.gates(ids, f, mask, mix, 2 if ep == 0 else 4, use)
            cost = nll(gates, match, lp).sum()
            opt.zero_grad(set_to_none=True)
            sparse.zero_grad(set_to_none=True)
            cost.backward()
            m.shared.grad.div_(len(ix))
            m.bias.grad.div_(len(ix))
            opt.step()
            if use:
                sparse.step()
            total += float(cost.detach())
            count += len(ix)
        print(
            mode,
            ep + 1,
            "active mean nll",
            round(total / count, 6),
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if not limit:
        np.savez(
            "cache/" + mode + ".npz",
            shared=m.shared.detach().numpy(),
            bias=m.bias.detach().numpy(),
            local=m.local.weight.detach().numpy(),
        )
    return m


if __name__ == "__main__":
    cache_probs("cache/first.npz")
    for name in ("linked", "isolated", "shared"):
        fit(name)
