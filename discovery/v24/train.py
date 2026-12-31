"""Train real token predictors. Loss is on Python targets or raw source completion."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from examples24 import Codec, records
from model import Sense


def export(model, codec, history, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    scales = {}
    for name, t in model.state_dict().items():
        a = t.detach().cpu().numpy()
        if a.ndim == 2:
            scales[name] = float(max(abs(a).max(), 1e-8)) / 127
            a = np.rint(a / scales[name]).astype("int8")
        arrays[name] = a
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    info = {
        "config": model.config,
        "words": codec.words,
        "scales": scales,
        "history": history,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    path.with_suffix(".json").write_text(json.dumps(info, separators=(",", ":")) + "\n")


def load(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    net = Sense(**meta["config"])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as arrays:
        net.load_state_dict(
            {
                k: torch.tensor(a, dtype=torch.float32) * meta["scales"].get(k, 1.0)
                for k, a in arrays.items()
            }
        )
    return net.eval(), Codec(meta["words"])


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    rows = records()
    if args.large:
        from pretrain import mix

        rows = mix(rows)
    if args.extra:
        # Data only. Never import or run any code supplied by a training file.
        with args.extra.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                q, c = item.get("prompt", ""), item["code"]
                if not (isinstance(q, str) and isinstance(c, str) and c.strip()):
                    raise ValueError("Expected text prompt and nonempty Python source")
                rows.append((q, c))
    codec = Codec.create(rows)
    context = 256 if args.large else 128
    examples = []
    for q, c in rows:
        ids, first = codec.row(q, c) if q else ([7] + codec.encode(c) + [3], 0)
        if len(ids) <= context:
            examples.append((ids, first))
    d, layers = (512, 6) if args.large else (96, 3)
    net = Sense(len(codec.words), d, layers, context, args.mode)
    net.to(device)
    if args.large and sum(p.numel() for p in net.parameters()) < 20_000_000:
        raise ValueError("pilot size")
    print(
        "parameters",
        sum(p.numel() for p in net.parameters()),
        "rows",
        len(examples),
        "vocab",
        len(codec.words),
        "tokens",
        sum(len(e[0]) for e in examples),
        flush=True,
    )
    bs = args.batch
    # Bucket by length, pack batches once, and shuffle the batch order each pass.
    examples.sort(key=lambda r: len(r[0]))
    batches = []
    for i in range(0, len(examples), bs):
        group = examples[i : i + bs]
        n = len(group[-1][0])
        ids = torch.tensor([x + [0] * (n - len(x)) for x, _ in group])
        mask = (ids[:, 1:] != 0) & (
            torch.arange(n - 1)[None, :]
            >= torch.tensor([first for _, first in group])[:, None]
        )
        batches.append((ids[:, :-1], mask, ids[:, 1:][mask]))
    opt = torch.optim.AdamW(
        net.parameters(), weight_decay=0.02, betas=(0.9, 0.97), fused=True
    )
    history = []
    start = time.time()
    steps = 0
    total = args.epochs * len(batches)
    for epoch in range(args.epochs):
        rng.shuffle(batches)
        losses = count = wrong = 0
        net.train()
        for x, mask, refs in batches:
            x, mask, refs = x.to(device), mask.to(device), refs.to(device)
            steps += 1
            lr = (
                args.lr
                * min(1.0, steps / 30)
                * (0.15 + 0.85 * (1 + math.cos(math.pi * steps / total)) / 2)
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            scores = net(x, mask)
            loss = F.cross_entropy(scores, refs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses += loss.item() * len(refs)
            count += len(refs)
            wrong += int((scores.detach().argmax(-1) != refs).sum())
            if args.large and steps % 20 == 0:
                print(
                    steps,
                    total,
                    round(time.time() - start, 1),
                    round(losses / count, 4),
                    flush=True,
                )
        row = {
            "epoch": epoch + 1,
            "tokens": count,
            "wrong": wrong,
            "loss": round(losses / count, 6),
        }
        history.append(row)
        print(args.mode, round(time.time() - start, 1), row, flush=True)
        if epoch + 1 == args.epochs or not args.large and epoch in [3, 7, 11]:
            export(net, codec, history, args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["connected", "dense", "independent", "stopped"],
        default="connected",
    )
    p.add_argument("--seed", type=int, default=2401)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--large", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--extra", type=Path, help="Optional authorized JSONL training data")
    p.add_argument("--out", type=Path, default=Path("connected"))
    main(p.parse_args())
