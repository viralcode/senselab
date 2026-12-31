"""CPU decoder and upper-block fine-tuning. Weights stored in llama2.c order."""

import math
import os
import time
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch import nn

W = Path("work")
torch.set_num_threads(int(os.getenv("SL_THREADS", "5")))
torch.set_num_interop_threads(1)
D, H, L, V = 288, 768, 6, 4096
angles = torch.arange(256)[:, None] * 10000.0 ** (-torch.arange(24) / 24.0)
COS, SIN = angles.cos(), angles.sin()


def rotate(t):
    a = t.reshape(*t.shape[:2], 6, 24, 2).transpose(1, 2)
    x, y = a.unbind(-1)
    c = COS[: t.size(1)]
    s = SIN[: t.size(1)]
    return torch.stack((x * c - y * s, x * s + y * c), -1).flatten(-2)


def norm(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * w


class Block(nn.Module):
    def __init__(self, mats, i):
        super().__init__()
        for k, v in mats.items():
            setattr(self, k, nn.Parameter(v[i].contiguous().clone()))

    def forward(self, x):
        z = norm(x, self.att)
        q, k, v = F.linear(z, self.qkv).chunk(3, -1)
        a = F.scaled_dot_product_attention(
            rotate(q),
            rotate(k),
            v.view(*v.shape[:2], 6, 48).transpose(1, 2),
            is_causal=True,
        )
        x = x + F.linear(a.transpose(1, 2).reshape_as(x), self.out)
        u, v = F.linear(norm(x, self.ff), self.up).chunk(2, -1)
        return x + F.linear(F.silu(u) * v, self.down)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        f = open(W / "tiny.bin", "rb")
        assert np.fromfile(f, "<i4", 7).tolist() == [D, H, L, 6, 6, 32000, 256]

        def read(*shape):
            return torch.from_numpy(
                np.fromfile(f, "<f4", math.prod(shape)).reshape(shape)
            )

        ids = json.load(open(W / "vocab.json"))[2]
        self.emb = nn.Parameter(read(32000, D)[ids])
        att = read(L, D)
        qkv = torch.cat([read(L, D, D) for _ in range(3)], 1)
        out = read(L, D, D)
        ff = read(L, D)
        up = read(L, H, D)
        down = read(L, D, H)
        up = torch.cat([up, read(L, H, D)], 1)
        mats = dict(att=att, qkv=qkv, out=out, ff=ff, up=up, down=down)
        self.blocks = nn.ModuleList(Block(mats, i) for i in range(L))
        self.final = nn.Parameter(read(D))

    def forward(self, ids):
        z = self.emb[ids]
        for block in self.blocks:
            z = block(z)
        return F.linear(norm(z, self.final), self.emb)


def loss(model, rows):
    x = torch.from_numpy(rows.astype(np.int64))
    return F.cross_entropy(
        model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), ignore_index=0
    )


def tune():
    torch.manual_seed(514)
    m = Decoder().requires_grad_(False)
    m.blocks[-1].requires_grad_(True)
    m.final.requires_grad_(True)
    print(
        "parameters",
        sum(x.numel() for x in m.parameters()),
        "trainable",
        sum(x.numel() for x in m.parameters() if x.requires_grad),
    )
    data = np.load(W / "train.npy")
    dev = np.load(W / "valid.npy")[:64]
    rng = np.random.default_rng(514)
    opt = torch.optim.AdamW(
        [x for x in m.parameters() if x.requires_grad],
        lr=3e-5,
        weight_decay=0.01,
        fused=True,
    )
    start = time.time()
    s = 0
    tokens = 0

    @torch.no_grad()
    def report(i):
        devloss = np.mean([loss(m, a).item() for a in np.split(dev, 8)])
        print(
            "step",
            i,
            "targets",
            tokens,
            "dev nll",
            round(devloss, 5),
            "seconds",
            round(time.time() - start, 1),
            flush=True,
        )
        if i:
            np.savez(
                W / f"tuned{i}.npz",
                **{
                    k: v.detach().numpy()
                    for k, v in m.named_parameters()
                    if v.requires_grad
                },
            )

    report(0)
    for i, b in enumerate(rng.permutation(len(data))[:12288].reshape(-1, 16), 1):
        batch = data[b, :193]
        tokens += np.count_nonzero(batch[:, 1:])
        opt.param_groups[0]["lr"] = (
            0.00006 * min(1, i / 40) * (0.2 + 0.8 * math.cos(math.pi * i / 1536) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        batch_loss = loss(m, batch)
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        s += batch_loss.item()
        if i in (4, 16, 32) or i % 64 == 0:
            print(i, round(s / i, 4), round(time.time() - start, 1), flush=True)
        if i in (128, 256, 512, 768):
            report(i)


if __name__ == "__main__":
    tune()
