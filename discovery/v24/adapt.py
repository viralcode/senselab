"""Post hoc wording augmentation with replay. Never use a withheld operation pair."""

import itertools
import random

import torch

from examples24 import HOLD, NAMES, OPS, ROOT, WORDS, Codec, collection, records
from model import Sense
from train import export, load


def augmented():
    rng = random.Random(2450)
    wrappers = {
        "return": "list",
        "sum": "sum",
        "sort": "sorted",
        "find the maximum of": "max",
        "find the minimum of": "min",
    }
    for op, term, neg in itertools.product(range(6), range(1, 8), [False, True]):
        if (op, term) in HOLD:
            continue
        val = ("-" if neg else "") + "@1@"
        for cmd, wrap in wrappers.items():
            _, target = collection(op, term, wrap, neg, 0)
            for _ in range(6):
                subject = rng.choice(
                    [
                        "for numbers",
                        "from values",
                        "for a list of values",
                        "use the numbers",
                        "take the numbers",
                        "given a list of numbers",
                        "from a list of integers",
                        "using values",
                        "keep numbers",
                        "for inputs",
                    ]
                )
                cut = rng.choice([WORDS[op], OPS[op]]) + " " + val
                sep = rng.choice([", ", ". now ", " and ", " then ", " "])
                polite = rng.choice(["", "please ", "can you ", ""])
                obj = rng.choice(["their ", "the ", "", "the corresponding "])
                yield (
                    subject + " " + cut + sep + polite + cmd + " " + obj + NAMES[term],
                    target,
                )
    # Interleave the prior tasks to counter forgetting.
    yield from rng.sample(records(), 2600)


def run(out, mode="connected"):
    torch.set_num_threads(2 if mode == "connected" else 1)
    torch.manual_seed(2450)
    rng = random.Random(2450)
    base, old = load(ROOT / mode)
    rows = list(augmented())
    words = old.words + [w for w in Codec.create(rows).words if w not in old.ids]
    codec = Codec(words)
    net = Sense(len(words), mode=mode)
    with torch.no_grad():
        for name, p in net.named_parameters():
            original = base.state_dict()[name]
            p[: len(original)].copy_(original)
    batches = []
    items = [codec.row(q, c) for q, c in rows]
    rng.shuffle(items)
    items.sort(key=lambda item: len(item[0]))
    for i in range(0, len(items), 64):
        batch = items[i : i + 64]
        n = len(batch[-1][0])
        ids = torch.tensor([a + [0] * (n - len(a)) for a, b in batch])
        valid = (ids[:, 1:] != 0) & (
            torch.arange(n - 1)[None, :] >= torch.tensor([b for a, b in batch])[:, None]
        )
        batches.append((ids[:, :-1], valid, ids[:, 1:][valid]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.01, fused=True)
    history = []
    print(len(items), len(words), sum(p.numel() for p in net.parameters()))
    for e, lr in enumerate([0.0007, 0.0007, 0.0005, 0.00035, 0.00022, 0.0001], 1):
        opt.param_groups[0]["lr"] = lr
        rng.shuffle(batches)
        wrong = count = 0
        for x, mask, y in batches:
            opt.zero_grad(set_to_none=True)
            scores = net(x, mask)
            loss = torch.nn.functional.cross_entropy(scores, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.8)
            opt.step()
            wrong += int((scores.detach().argmax(1) != y).sum())
            count += len(y)
        history.append({"epoch": e, "tokens": count, "wrong": wrong})
        print(history[-1], flush=True)
    export(net, codec, history, out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    if parser.parse_args().dense:
        run(ROOT / "dense_adapted", "dense")
    else:
        run(ROOT / "adapted")
