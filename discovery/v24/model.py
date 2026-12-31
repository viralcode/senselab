"""Causal attention with four fully differentiable, communicating feed-forward experts."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)
        if mode != "dense":
            self.route = nn.Linear(d, 4)
            self.links = nn.Parameter(torch.zeros(4, 4))

    def combine(self, x, h):
        # Each slice of up/down is an independent nonlinear expert. Peers
        # communicate before projecting their joint output back to the residual.
        groups = h.unflatten(-1, (4, -1))
        gates = self.route(x).softmax(-1)
        if self.mode != "independent":
            mix = (self.links - 4 * torch.eye(4, device=x.device)).softmax(-1)
            send = groups.detach() if self.mode == "stopped" else groups
            peers = (send.transpose(-1, -2) @ mix.T).transpose(-1, -2)
            groups = groups + 0.5 * peers
        return (groups * (4 * gates.unsqueeze(-1))).flatten(-2)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, d // 32, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        h = self.norm2(x)
        e = F.relu(self.up(h))
        if self.mode != "dense":
            e = self.combine(h, e)
        return x + self.down(e)


class Sense(nn.Module):
    def __init__(self, vocab, d=96, layers=3, context=128, mode="connected"):
        super().__init__()
        self.config = {
            "vocab": vocab,
            "d": d,
            "layers": layers,
            "context": context,
            "mode": mode,
        }
        self.token = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(context, d)
        self.blocks = nn.ModuleList(Block(d, mode) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.apply(self.init)
        for block in self.blocks:
            if mode != "dense":
                nn.init.zeros_(block.route.weight)
            for module in (block.proj, block.down):
                nn.init.normal_(module.weight, 0, 0.03 / math.sqrt(layers))

    @staticmethod
    def init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.04)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids, mask=None):
        x = self.token(ids) + self.pos.weight[: ids.size(1)]
        for block in self.blocks:
            x = block(x)
        y = self.norm(x)
        return self.head(y if mask is None else y[mask])
