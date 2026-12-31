"""Grow residual experts without changing the function at the growth step."""

import torch
from torch import nn

from common import V24

# isort: split
from model import Block, Sense
from train import load


class Branch(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.read = nn.Linear(d, d // 2)
        self.write = nn.Linear(d // 2, d, bias=False)
        self.gate = nn.Linear(d, 1)
        nn.init.zeros_(self.write.weight)

    def forward(self, h, shared):
        # Both pathways stay differentiable. The specialist can correct the
        # experts' consensus and influence all subsequent attention layers.
        msg = torch.relu(self.read(h + shared))
        return self.gate(h).sigmoid() * self.write(msg)


class GrowingBlock(Block):
    def __init__(self, d):
        super().__init__(d, "connected")
        self.branches = nn.ModuleList()

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, d // 32, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        h = self.norm2(x)
        hidden = self.combine(h, torch.relu(self.up(h)))
        shared = self.down(hidden)
        output = x + shared
        for extra in self.branches:
            output = output + extra(h, shared)
        return output


class Network(Sense):
    def __init__(self, vocab, d=512, layers=6, context=2048, branches=0):
        super().__init__(vocab, d, layers, context, mode="connected")
        self.config.pop("mode")
        self.config["branches"] = 0
        self.blocks = nn.ModuleList(GrowingBlock(d) for _ in range(layers))
        self.blocks.apply(self.init)
        for _ in range(branches):
            self.grow()

    def grow(self):
        params = []
        for block in self.blocks:
            branch = Branch(self.config["d"]).to(self.token.weight.device)
            block.branches.append(branch)
            params.extend(branch.parameters())
        self.config["branches"] += 1
        return params

    @torch.no_grad()
    def warm_start(self, codec):
        parent, old = load(V24 / "pilot")
        if codec.words[: len(old.words)] != old.words:
            raise ValueError("Tokenizer mismatch")
        for key, source in parent.named_parameters():
            target = self.get_parameter(key)
            target[: len(source)].copy_(source)
            if key == "pos.weight":
                # Preserve old positions, with small offsets to break ties.
                for i in range(len(source), len(target), len(source)):
                    chunk = target[i : i + len(source)]
                    chunk.mul_(0.05).add_(source[: len(chunk)])
