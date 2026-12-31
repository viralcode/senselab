"""Shared cached decoding for the long-context and browser checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import ROOT

# isort: split
from examples24 import Codec, fill, slots
from train import load

from network import Network


def open_writer(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    if "branches" not in meta["config"]:
        return load(path)
    net = Network(**meta["config"])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        net.load_state_dict(
            {
                k: torch.tensor(v, dtype=torch.float32) * meta["scales"].get(k, 1)
                for k, v in data.items()
            }
        )
    return net.eval(), Codec(meta["words"])


def increment(net, ids, cache):
    start = cache[0][0].size(2) if cache[0] is not None else 0
    x = net.token(ids) + net.pos.weight[start : start + ids.size(1)]
    for l, block in enumerate(net.blocks):
        b, t, d = x.shape
        q, k, v = (
            block.qkv(block.norm1(x))
            .view(b, t, 3, d // 32, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if cache[l] is not None:
            if t != 1:
                raise ValueError("Append one token at a time")
            k = torch.cat((cache[l][0], k), dim=2)
            v = torch.cat((cache[l][1], v), dim=2)
        cache[l] = k, v
        a = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=start == 0
        )
        x = x + block.proj(a.transpose(1, 2).reshape(b, t, d))
        h = block.norm2(x)
        e = block.up(h).relu()
        if block.mode != "dense":
            e = block.combine(h, e)
        shared = block.down(e)
        x = x + shared
        for branch in getattr(block, "branches", []):
            x = x + branch(h, shared)
    return net.head(net.norm(x[:, -1]))


@torch.no_grad()
def decode(net, codec, text, group=1, temperature=0.0, limit=128, copy=True):
    prompt, nums = slots(text) if copy else (text, [])
    initial = [1] + codec.encode(prompt) + [2]
    budget = min(net.config["context"] - len(initial), limit)
    if budget <= 0:
        raise ValueError("Prompt exceeds model context")
    cache = [None] * len(net.blocks)
    ids = torch.tensor([initial] * group, device=net.pos.weight.device)
    paths = [[] for _ in range(group)]
    for _ in range(budget):
        logits = increment(net, ids, cache)
        ids = (
            torch.multinomial((logits / temperature).softmax(-1), 1)
            if temperature
            else logits.argmax(-1, keepdim=True)
        )
        for seq, token in zip(paths, ids.flatten().tolist(), strict=True):
            if not seq or seq[-1] != 3:
                seq.append(token)
        if all(seq[-1] == 3 for seq in paths):
            break
    for seq in paths:
        code = ""
        if seq[-1] == 3:
            try:
                raw = codec.decode(seq[:-1])
                code = fill(raw, nums) if copy else raw
            except (IndexError, UnicodeError):
                pass
        yield code, initial, seq


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--weights", type=Path, default=ROOT / "policy")
    p.add_argument("--limit", type=int, default=160)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(3)
    model, vocab = open_writer(args.weights)
    result = next(
        decode(
            model.to(args.device),
            vocab,
            args.prompt,
            limit=args.limit,
            copy=model.config["context"] < 2048,
        )
    )[0]
    if not result:
        p.error("No complete draft in the configured token limit")
    print(result)
