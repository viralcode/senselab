"""Joint instruction tuning. The decoder sees a complete request and all earlier tokens."""

import json, sys, random, itertools
from pathlib import Path
import torch
from torch.nn import functional as F
import repositories
from inference import open_writer
from train import export
from stream import Stream

FILTERS = [
    ("keep positive numbers", "x > 0", lambda x: x > 0),
    ("keep negative numbers", "x < 0", lambda x: x < 0),
    ("keep even numbers", "x % 2 == 0", lambda x: x % 2 == 0),
    ("keep odd numbers", "x % 2 != 0", lambda x: x % 2 != 0),
    ("drop zeros", "x != 0", lambda x: x != 0),
    ("keep all numbers", "True", lambda x: True),
]
MAPS = [
    ("square each", "x * x", lambda x: x * x),
    ("double each", "2 * x", lambda x: 2 * x),
    ("negate each", "-x", lambda x: -x),
    ("take absolute values", "abs(x)", abs),
    ("increment each", "x + 1", lambda x: x + 1),
    ("cube each", "x ** 3", lambda x: x**3),
    ("decrement each", "x - 1", lambda x: x - 1),
    ("triple each", "3 * x", lambda x: 3 * x),
]
END = [
    ("sort ascending", "sorted(v)", sorted),
    ("reverse the list", "v[::-1]", lambda v: v[::-1]),
    ("return the sum", "sum(v)", sum),
    ("return the list", "v", list),
    ("return the largest", "max(v, default=None)", lambda v: max(v, default=None)),
    ("return the smallest", "min(v, default=None)", lambda v: min(v, default=None)),
]
PREFIX = ["", "please ", "write python to ", "create a function to ", "using python "]
SPECIAL = [
    (
        [
            "a while loop",
            "a while loop in python",
            "a while loop to count up to n",
            "a counter using a while loop",
            "a loop using while",
        ],
        "n",
        "i = 0\n    while i < n:\n        print(i)\n        i += 1",
    ),
    (
        [
            "a search for a 2d array",
            "a matrix search",
            "a search in a 2d list",
            "a function to find a target in a matrix",
            "a 2d array search",
        ],
        "data, target",
        "for i, row in enumerate(data):\n        for j, x in enumerate(row):\n            if x == target:\n                return (i, j)\n    return None",
    ),
    (
        [
            "a factorial function",
            "a function for factorial",
            "a factorial loop",
            "a function to calculate factorial",
        ],
        "n",
        "if n < 0:\n        raise ValueError(n)\n    v = 1\n    for i in range(1, n + 1):\n        v *= i\n    return v",
    ),
    (
        [
            "a palindrome checker",
            "a function to check for a palindrome",
            "a palindrome test",
        ],
        "s",
        "return s == s[::-1]",
    ),
    (
        ["a frequency counter", "a word counter", "a function to count each word"],
        "data",
        "v = {}\n    for x in data:\n        v[x] = v.get(x, 0) + 1\n    return v",
    ),
    (
        [
            "a function to flatten rows",
            "a matrix flattener",
            "a function to flatten a matrix",
        ],
        "data",
        "return [x for row in data for x in row]",
    ),
]


def combos(held):
    for i, j, k in itertools.product(
        range(len(FILTERS)), range(len(MAPS)), range(len(END))
    ):
        if ((i + 3 * j + 5 * k) % 7 == 0) != held:
            continue
        (f, cond, pred), (m, expr, fun), (e, ret, agg) = FILTERS[i], MAPS[j], END[k]
        code = f"def solve(data):\n    v = [{expr} for x in data if {cond}]\n    return {ret}\n"

        def expected(xs, p=pred, g=fun, a=agg):
            return a([g(x) for x in xs if p(x)])

        yield " then ".join([f, m, e]), code, expected


def instructions():
    for q, c, _ in combos(False):
        for prefix in PREFIX:
            yield prefix + q, c
    for qs, args, body in SPECIAL:
        for q in qs:
            for start in [
                "create ",
                "write ",
                "make ",
                "give me ",
                "show me ",
                "implement ",
                "build ",
            ]:
                yield start + q, "def solve(" + args + "):\n    " + body + "\n"


def fit(base, folder, out, steps=720):
    torch.manual_seed(2829)
    torch.set_num_threads(3)
    rng = random.Random(2829)
    model, codec = open_writer(base)
    model.train()
    rows = [codec.row(q, c) for q, c in instructions()]
    assert not {c for q, c, _ in combos(True)} & {c for q, c in instructions()}
    main = [r for r in rows if len(r[0]) <= 128]
    if len(main) != len(rows):
        raise ValueError("Length overflow")
    data = Stream(folder, 128, 28)
    if data.codec.words != codec.words:
        raise ValueError("Vocabulary mismatch")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, betas=(0.9, 0.98))
    history = []
    for step in range(steps):
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0004
        batch = rng.choices(main, k=12)
        n = max(len(t) for t, _ in batch)
        x = torch.tensor([t + [0] * (n - len(t)) for t, _ in batch])
        y = x[:, 1:].clone()
        y[
            (y == 0)
            | (
                torch.arange(n - 1)[None, :]
                < torch.tensor([a for _, a in batch])[:, None]
            )
        ] = -100
        if step % 5 == 4:
            x, y = data.batch((step // 5) * 5, 5, torch.device("cpu"))
        else:
            x = x[:, :-1]
        mask = y.ne(-100)
        loss = F.cross_entropy(model(x, mask), y[mask])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step + 1 == steps:
            history.append(
                dict(
                    step=step + 1,
                    loss=loss.item(),
                    batch="repository mix" if step % 5 == 4 else "instructions",
                )
            )
            print(history[-1], flush=True)
    export(model, codec, history, out)


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
