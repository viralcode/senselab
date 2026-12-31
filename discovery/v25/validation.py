"""Diagnostic for code tokens, given the correct prefix. No answer sampling."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from common import ROOT

# isort: split
from corpus import program, render
from inference import open_writer
from network import Network


def check_split(manifest):
    blocks = manifest["blocks"]
    maximum = max(b["rows"] - b["legacy_rows"] for b in blocks) * len(blocks)
    if maximum > 5_700_000:
        raise ValueError(
            "Corpus overlaps reserved workflow ranges. Choose new validation IDs."
        )


@torch.no_grad()
def validate(model, codec, count=64):
    if not 1 <= count <= 10000:
        raise ValueError("Use 1 to 10000 validation examples")
    device = model.token.weight.device
    previous = model.training
    model.eval()
    total = correct = 0
    loss = 0.0
    for i in range(0, count, 8):
        rows = [
            codec.row(*render(program(6_100_000 + j)))
            for j in range(i, min(count, i + 8))
        ]
        size = max(len(x) for x, _ in rows)
        ids = torch.tensor([x + [0] * (size - len(x)) for x, _ in rows], device=device)
        mask = (ids[:, 1:] != 0) & (
            torch.arange(size - 1, device=device)[None, :]
            >= torch.tensor([a for x, a in rows], device=device)[:, None]
        )
        gold = ids[:, 1:][mask]
        logits = model(ids[:, :-1], mask)
        loss += F.cross_entropy(logits, gold, reduction="sum").item()
        total += len(gold)
        correct += int((logits.argmax(-1) == gold).sum())
    model.train(previous)
    return {
        "rows": count,
        "targets": total,
        "mean_loss": loss / total,
        "correct": correct,
        "accuracy": correct / total,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("writer", type=Path, nargs="?", default=ROOT / "writer")
    p.add_argument("--output", type=Path, default=ROOT / "validation.json")
    args = p.parse_args()
    torch.set_num_threads(3)
    info = json.loads((ROOT / "progress.json").read_text())
    check_split(json.loads((ROOT / "corpus-manifest.json").read_text()))
    trained, codec = open_writer(args.writer)
    torch.manual_seed(info["plan"]["seed"])
    baseline = Network(**info["plan"]["config"])
    baseline.warm_start(codec)
    score = {"warm": validate(baseline, codec), "trained": validate(trained, codec)}
    print(score)
    args.output.write_text(json.dumps(score, indent=2) + "\n")
