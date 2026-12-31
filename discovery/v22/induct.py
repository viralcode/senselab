"""Learning operator probabilities from behavior. No text or function IDs."""

import json
import math
import operator
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

R = Path(__file__).resolve().parent
# The insertion order is the guide's output vocabulary, shared with synth.js.
OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "//": operator.floordiv,
    "%": operator.mod,
    "min": min,
    "max": max,
    "abs": lambda x, _: abs(x),
    "square": lambda x, _: x * x,
}
OPS = list(OPERATORS)


def features(xs, y):
    row = [len(xs) / 3]
    for x in [y] + xs + [0] * (3 - len(xs)):
        row.extend(
            [
                math.copysign(math.log1p(abs(x)), x) / 6,
                float(x < 0),
                float(x == 0),
                float(x == 1),
                x % 2,
            ]
        )
    for x in xs + [0] * (3 - len(xs)):
        row.extend(
            [
                float(x == y),
                float(x < y),
                float(abs(x) < abs(y)),
                float(x != 0 and y % x == 0),
                float(y != 0 and x % y == 0),
                float(x * x == y),
                float(abs(x) == y),
            ]
        )
    return row


def generate(n, seed):
    rng = random.Random(seed)
    samples = []
    labels = []
    while len(samples) < n:
        arity = rng.randint(1, 3)
        inputs = [[rng.randint(-15, 16) for _ in range(arity)] for i in range(6)]
        cols = list(map(list, zip(*inputs)))
        vals = rng.choice(cols)
        operators = set()
        count = rng.randint(1, 3)
        for _ in range(count):
            o = rng.randrange(len(OPS))
            b = rng.choice(cols + [[1] * 6, [2] * 6, [3] * 6])
            if OPS[o] in ("//", "%") and 0 in b:
                break
            apply = OPERATORS[OPS[o]]
            nextvals = [apply(x, y) for x, y in zip(vals, b)]
            if nextvals == vals or max(map(abs, nextvals)) > 500000:
                break
            vals = nextvals
            operators.add(o)
        else:
            if len(set(vals)) < 3 or vals in cols:
                continue
            samples.append([features(xs, y) for xs, y in zip(inputs, vals)])
            labels.append([float(i in operators) for i in range(len(OPS))])
    return torch.tensor(samples), torch.tensor(labels)


class Guide(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encode = nn.Linear(d, 80)
        self.peer = nn.Linear(20, 20, bias=False)
        self.links = nn.Parameter(torch.full((4, 4), -1.5))
        self.hidden = nn.Linear(80, 64)
        self.out = nn.Linear(64, len(OPS))

    def forward(self, x):
        h = self.encode(x).view(len(x), -1, 4, 20)
        z = (h + self.links.sigmoid() @ self.peer(h).tanh()).tanh().flatten(2)
        return self.out(self.hidden(z.mean(1)).relu())


if __name__ == "__main__":
    torch.manual_seed(322)
    torch.set_num_threads(3)
    x, y = generate(48000, 283)
    xt, yt = generate(3000, 400)
    net = Guide(x.shape[-1])
    optim = torch.optim.AdamW(net.parameters(), lr=0.004)
    loss = nn.BCEWithLogitsLoss()
    for e in range(16):
        for ix in torch.randperm(len(x)).split(384):
            batch_loss = loss(net(x[ix]), y[ix])
            optim.zero_grad()
            batch_loss.backward()
            optim.step()
        with torch.no_grad():
            prob = net(xt)
            top1 = yt.gather(1, prob.argmax(1, keepdim=True)).mean().item()
            print(e, loss(prob, yt).item(), top1, flush=True)
    (R / "guide.json").write_text(
        json.dumps(
            {
                "words": [],
                "ops": OPS,
                "train": len(x),
                "validation": len(xt),
                "top1": top1,
            }
        )
    )
    np.savez_compressed(
        R / "guide.npz", **{k: v.detach().numpy() for k, v in net.state_dict().items()}
    )
