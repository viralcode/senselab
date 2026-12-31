"""A neural gate predicts broad domains only. It cannot output a function ID."""

from data import *

sys.path.append(str(R.parent / "v21"))
import everyday, algorithms, practical
import steps, tasks

for module in [everyday, algorithms, practical]:
    module.R = R.parent / "v21"
from everyday import everyday_examples
from algorithms import algo_examples
from chains import chain_pairs
import torch, numpy as np
from torch import nn


def build():
    torch.manual_seed(308)
    torch.set_num_threads(2)
    pool = []
    from practical import pairs

    labels = [
        "general",
        "loops",
        "chains",
        "algos",
        "arrays",
        "practical",
        "tasks",
        "steps",
    ]
    import collections, math

    word_counts = collections.defaultdict(set)
    for j, f in enumerate(
        [
            everyday_examples,
            loop_examples,
            chain_pairs,
            algo_examples,
            array_examples,
            pairs,
            tasks.pairs,
            steps.pairs,
        ]
    ):
        for q, code in f():
            if j == 7:
                q = q.split(" ", 2)[-1]
            if j != 2:
                for w in features(q):
                    word_counts[w].add((j, code))
            pool.append((features(q), j))
    counts = {w: len(s) for w, s in word_counts.items() if " " not in w}
    (R / "counts.json").write_text(json.dumps(counts, sort_keys=True))
    # Include short forms, since variable-name words should not drive routing.
    extra = [
        [
            "implement a linked list",
            "binary search",
            "two sum",
            "fibonacci sequence",
            "sort an array",
            "while true and break",
            "loop over a dictionary",
            "for loop through a list",
            "factorial with a while loop",
            "while loop until quit",
            "if else",
            "class",
            "reverse a string",
            "read csv",
            "nested for loops",
            "nested while loops",
            "show a try except block",
            "merge two dictionaries",
        ],
        [
            "while loop",
            "for loop",
            "simple while",
            "for i in range",
            "print a range of numbers",
            "while loop counting up",
            "while loop counting down",
            "loop from 1 to 10",
            "print 1 to 10 using while",
            "count to 100",
            "print odd numbers from 1 to 9",
            "print from 0 to 20",
        ],
        [
            "remove duplicates then sort",
            "remove duplicates and sort descending",
            "double then count",
            "strip punctuation then lowercase",
            "reverse then deduplicate then sum",
        ],
        [
            "test for an armstrong number",
            "find the longest word",
            "sum of an arithmetic progression",
            "identity matrix",
            "spiral traversal",
            "calculate edit distance",
        ],
        [
            "2d search",
            "2d array search",
            "search a grid",
            "search a matrix",
            "search in a two dimensional array",
            "find all coordinates of a target",
            "count even numbers in a list",
            "find matching elements in a 3d list",
        ],
    ]
    for j, qs in enumerate(extra):
        for q in qs:
            for pre in [
                "",
                "please write a ",
                "make a ",
                "how do i code a ",
                "create a ",
                "show me a ",
                "example of a ",
            ]:
                pool.append((features(pre + q), j))
    vocab = sorted({w for q, j in pool for w in q})
    ids = {w: i + 1 for i, w in enumerate(vocab)}
    x = nn.utils.rnn.pad_sequence(
        [torch.tensor([ids[w] for w in q]) for q, j in pool], batch_first=True
    )
    y = torch.tensor([j for q, j in pool])
    emb = nn.Embedding(len(ids) + 1, 24, padding_idx=0)
    nn.init.normal_(emb.weight, std=0.06)
    emb.weight.data[0].zero_()
    out = nn.Linear(24, len(labels))
    opt = torch.optim.AdamW([*emb.parameters(), *out.parameters()], lr=0.013)
    for e in range(15):
        hits = 0
        for i in torch.randperm(len(y)).split(448):
            z = x[i]
            if e < 12:
                z = z.masked_fill(torch.rand(z.shape) < 0.06, 0)
            scores = out(torch.tanh(emb(z).sum(1)))
            loss = nn.functional.cross_entropy(scores, y[i])
            hits += int((scores.argmax(1) == y[i]).sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(e, hits, len(y), flush=True)
    (R / "selector.json").write_text(
        json.dumps(dict(words=vocab, labels=labels, pairs=len(y)))
    )
    np.savez_compressed(
        R / "selector.npz",
        vectors=emb.weight.detach().numpy(),
        w=out.weight.detach().numpy(),
        b=out.bias.detach().numpy(),
    )


if __name__ == "__main__":
    build()
