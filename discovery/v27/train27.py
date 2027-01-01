"""Train the wording encoder with positional word prediction and a contrastive loss."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from env27 import ROOT
from language import features, vector
from variants import PARAPHRASES
from tune import examples


def progressive(text):
    verb, sep, tail = text.partition(" ")
    irregular = {
        "get": "getting",
        "trim": "trimming",
        "drop": "dropping",
        "strip": "stripping",
        "sum": "summing",
        "split": "splitting",
        "put": "putting",
        "flip": "flipping",
        "begin": "beginning",
        "take": "taking",
    }
    if (
        verb
        not in "remove return change convert read move trim strip add subtract multiply take keep drop join split sum square rotate order write reverse extract count sort arrange filter flatten copy discard calculate select negate get show divide parse turn begin put flip".split()
    ):
        return []
    word = irregular.get(verb, verb.removesuffix("e") + "ing")
    return [f"begin by {word} {tail}", f"finish by {word} {tail}"]


def dataset():
    # Each row gives a canonical instruction followed by equivalent natural language.
    rng = random.Random(2741)
    phrases = {}
    for line in (ROOT / "phrases.txt").read_text().splitlines():
        key, *more = line.split("|")
        phrases[key] = list(dict.fromkeys([key, *more, *PARAPHRASES.get(key, [])]))
    if set(phrases) != dict(examples()).keys():
        raise ValueError("Generator drift")
    labels = sorted(phrases)
    source = {}
    for i, key in enumerate(labels):
        for text in phrases[key]:
            variants = [
                text,
                "please " + text,
                "now " + text,
                "could you " + text,
                "can you " + text,
            ]
            variants.extend(progressive(text))
            words = text.split()
            for _ in range(2):
                eligible = [
                    j for j, w in enumerate(words) if len(w) >= 5 and "@" not in w
                ]
                if not eligible:
                    break
                j = rng.choice(eligible)
                w = words[j]
                k = rng.randrange(1, len(w) - 1)
                edit = w[:k] + w[k + 1] + w[k] + w[k + 2 :] if _ else w[:k] + w[k + 1 :]
                variants.append(" ".join(words[:j] + [edit] + words[j + 1 :]))
            for q in variants:
                if q in source and source[q] != i:
                    raise ValueError("Conflicting labels")
                source[q] = i
    return labels, source


def fit(out, steps):
    torch.set_num_threads(3)
    torch.manual_seed(2719)
    labels, source = dataset()
    counts = Counter()
    for text in source:
        counts.update({name for name, _ in features(text)})
    index = {
        key: i for i, key in enumerate(sorted(k for k, n in counts.items() if n >= 2))
    }
    scales = [
        min(2.7, math.log((len(source) + 1) / (counts[k] + 1)) ** 0.72) for k in index
    ]
    x = torch.tensor(np.stack([vector(t, index, scales) for t in source]))
    y = torch.tensor(list(source.values()))
    # Separate output vocabularies for each word position. The empty word means stop.
    chunks = [s.split() + [""] for s in labels]
    groups = [
        sorted({c[i] for c in chunks if i < len(c)})
        for i in range(max(map(len, chunks)))
    ]
    gold = torch.tensor(
        [
            [g.index(c[i]) if i < len(c) else -100 for i, g in enumerate(groups)]
            for c in chunks
        ]
    )
    encoder = nn.Parameter(torch.randn(len(index), 128) * 0.04)
    decoder = nn.Parameter(torch.randn(128, sum(map(len, groups))) * 0.04)
    centers = nn.Parameter(torch.randn(len(labels), 128) * 0.05)
    opt = torch.optim.AdamW([encoder, decoder, centers], lr=0.022, weight_decay=0.004)
    weights = torch.bincount(y).float().reciprocal()[y]
    # Related phrases share a center. Frequently confused opposites compete for margin.
    harder = torch.zeros(len(labels), len(labels))
    for a, b in [
        ("first", "last"),
        ("above", "below"),
        ("least", "most"),
        ("longer", "shorter"),
        ("left", "right"),
        ("ascending", "descending"),
        ("lowercase", "uppercase"),
        ("commas", "spaces"),
    ]:
        for j, q in enumerate(labels):
            if a in q and q.replace(a, b) in labels:
                k = labels.index(q.replace(a, b))
                harder[j, k] = harder[k, j] = 2.0
    print(
        len(source),
        "examples",
        len(index),
        "features",
        sum(map(len, groups)),
        "outputs",
        flush=True,
    )
    for tick in range(steps):
        batch = torch.multinomial(weights, 384, replacement=True)
        t = y[batch]
        z = F.normalize(torch.tanh(F.dropout(x[batch], 0.10) @ encoder))
        alignment = F.cross_entropy(16 * z @ F.normalize(centers).T + harder[t], t)
        logits = (z @ decoder).split(list(map(len, groups)), dim=1)
        loss = 0.65 * alignment + sum(
            F.cross_entropy(v, gold[t, i], reduction="sum")
            for i, v in enumerate(logits)
        ) / len(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if tick % 80 == 0:
            print(tick, float(loss.detach()), flush=True)
    meta = dict(
        valid=labels,
        features=list(index),
        scales=scales,
        groups=groups,
        threshold=0.42,
        examples=len(source),
        steps=steps,
        weights={
            k: np.round(v.detach().numpy().astype(float), 5).tolist()
            for k, v in [("encode", encoder), ("decode", decoder)]
        },
    )
    out.write_text(json.dumps(meta, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--output", type=Path, default=ROOT / "encoder.json")
    args = p.parse_args()
    fit(args.output, args.steps)
