"""Refit the readout on frozen, quantized features using training pairs alone."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from tune import examples, export, open_writer
from variants import expand


def fit(base, out):
    torch.set_num_threads(4)
    net, codec = open_writer(base)
    net.requires_grad_(False)
    rows = [codec.row(q, answer) for q, answer in expand(examples())]
    length = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([seq + [0] * (length - len(seq)) for seq, _ in rows])
    mask = (ids[:, 1:] != 0) & (
        torch.arange(length - 1)[None, :] >= torch.tensor([p for _, p in rows])[:, None]
    )
    gold = ids[:, 1:][mask]
    with torch.no_grad():
        h = net.token(ids[:, :-1]) + net.pos.weight[: length - 1]
        for block in net.blocks:
            h = block(h)
        states = net.norm(h[mask])
    weight = net.head.weight
    weight.requires_grad_(True)
    opt = torch.optim.AdamW([weight], lr=0.00042, weight_decay=0.0)
    logs = []
    for step in range(61):
        scale = weight.detach().abs().max() / 127
        rounded = (weight / scale).round().clamp(-127, 127) * scale
        effective = weight + (rounded - weight).detach()
        logits = F.linear(states, effective)
        loss = F.cross_entropy(logits, gold)
        with torch.no_grad():
            miss = int((logits.argmax(-1) != gold).sum())
            worst = float(logits.softmax(-1)[torch.arange(len(gold)), gold].min())
        logs.append(
            {"step": step, "minimum": worst, "errors": miss, "loss": loss.item()}
        )
        if step % 5 == 0 or worst > 0.85:
            print(logs[-1], flush=True)
        if worst > 0.85:
            break
        if step == 60:
            raise ValueError("No calibrated export")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    export(net, codec, logs, out)
    print("Rechecked rounded output layer", len(gold), "training targets")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fit(a.base, a.out)
