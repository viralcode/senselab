"""Contrastive instruction/program matching with an auxiliary expert-routing loss."""

import collections
import json
import random
import re
from itertools import pairwise

import numpy as np

from corpus import ROOT, collections_pairs, shared

# isort: split
import steps
import tasks

from skills import pairs as skills_pairs

SOURCES = {
    "general": shared.everyday.everyday_examples,
    "algos": shared.algorithms.algo_examples,
    "practical": shared.practical.pairs,
    "tasks": tasks.pairs,
    "reduce": collections_pairs,
    "skills": skills_pairs,
    "steps": steps.pairs,
    "arrays": shared.data.array_examples,
    "loops": shared.data.loop_examples,
}


def prompt_words(query):
    return re.findall(r"[123]d|[a-z]+|\d+", query.lower().replace("_", " "))


def code_words(code):
    return re.findall(r"[a-z]+|\d+|==|!=|<=|>=|\*\*|//|[+\-*/%=<>[\]:.]", code.lower())


def grams(tokens):
    return tokens + [x + " " + y for x, y in pairwise(tokens)]


def examples():
    groups = collections.defaultdict(list)
    for expert, source in SOURCES.items():
        for q, code in source():
            if expert == "steps":
                if not q.startswith("beginstep endstep "):
                    continue
                q = q.split(" ", 2)[2]
            groups[(expert, code)].append(q)
    rng = random.Random(2303)
    for (expert, code), questions in groups.items():
        rng.shuffle(questions)
        for q in questions[:20]:
            yield expert, q, code


def learn():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(2303)
    torch.set_num_threads(4)
    rows = list(examples())
    labels = list(SOURCES)
    names, questions, codes = zip(*rows)
    unique = list(dict.fromkeys(codes))
    code_id = {c: i for i, c in enumerate(unique)}
    targets = torch.tensor([code_id[c] for c in codes])
    expert_ids = torch.tensor([labels.index(n) for n in names])

    def dataset(data, minimum, cap):
        counts = collections.Counter(t for ts in data for t in set(ts))
        words = sorted(
            t for t, count in counts.items() if count >= minimum or " " not in t
        )
        ids = {w: i + 1 for i, w in enumerate(words)}
        indices = nn.utils.rnn.pad_sequence(
            [
                torch.tensor([ids[w] for w in ts if w in ids][:cap], dtype=torch.long)
                for ts in data
            ],
            batch_first=True,
        )
        return words, indices

    q_words, qx = dataset([grams(prompt_words(q)) for q in questions], 3, 64)
    c_words, cx = dataset([grams(code_words(c)) for c in unique], 2, 128)
    dim = 80

    class Review(nn.Module):
        def __init__(self):
            super().__init__()
            self.text = nn.EmbeddingBag(
                len(q_words) + 1, dim, mode="sum", padding_idx=0
            )
            self.code = nn.EmbeddingBag(
                len(c_words) + 1, dim, mode="sum", padding_idx=0
            )
            self.peer = nn.Linear(20, 20, bias=False)
            self.links = nn.Parameter(torch.full((4, 4), -1.5))
            self.route = nn.Linear(dim, len(labels))
            for layer in [self.text, self.code]:
                nn.init.normal_(layer.weight, std=0.045)
                layer.weight.data[0].zero_()

        def state(self, x):
            groups = x.view(-1, 4, 20)
            h = groups + self.links.sigmoid() @ self.peer(groups).tanh()
            return h.flatten(1).tanh()

    net = Review()
    opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.02)
    stats = {
        "pairs": len(rows),
        "programs": len(unique),
        "parameters": sum(p.numel() for p in net.parameters()),
        "epochs": [],
    }
    print(stats, len(q_words), len(c_words), flush=True)
    for epoch in range(24):
        if epoch in (15, 21):
            for g in opt.param_groups:
                g["lr"] *= 0.4
        good = correct = 0
        for idx in torch.randperm(len(rows)).split(320):
            inp = qx[idx]
            if epoch < 21:
                inp = inp.masked_fill(torch.rand(inp.shape) < 0.12, 0)
            pos, ref = targets[idx].unique(return_inverse=True)
            context = net.state(net.text(inp))
            code = net.state(net.code(cx[pos]))
            logits = 22 * F.normalize(context) @ F.normalize(code).T
            route = net.route(context)
            loss = F.cross_entropy(logits, ref) + 0.32 * F.cross_entropy(
                route, expert_ids[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            good += int((logits.argmax(1) == ref).sum())
            correct += int((route.argmax(1) == expert_ids[idx]).sum())
        row = {"epoch": epoch + 1, "in_batch_hits": good, "routed": correct}
        print(row, flush=True)
        stats["epochs"].append(row)
    # Quantize each matrix independently, preserving exact zeros for padding.
    scales = {}
    packed = {}
    for key, param in net.state_dict().items():
        arr = param.detach().numpy()
        scales[key] = float(np.abs(arr).max()) / 127
        packed[key] = np.rint(arr / scales[key]).astype(np.int8)
    np.savez_compressed(ROOT / "review.npz", **packed)
    (ROOT / "review.json").write_text(
        json.dumps(
            {
                "words": q_words,
                "codeWords": c_words,
                "labels": labels,
                "stats": stats,
                "scales": scales,
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    learn()
