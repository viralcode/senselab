"""Word-level LSTM with a two-stage normalized vocabulary distribution."""

import collections
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = 128
H = 192
V = 12288
HEAD = 512
GROUP = 128
N = (V - HEAD) // GROUP
L = 63
torch.set_num_threads(int(os.environ.get("LM_THREADS", "5")))
torch.set_num_interop_threads(1)


def corpus():
    path = pathlib.Path("../readings/passages.json")
    if not path.exists():
        raise SystemExit("Run python ../readings/restore.py first")
    rows = json.loads(path.read_text())
    with np.load("../readings/audit.npz") as data:
        te = data["test"]
    tr = np.setdiff1d(np.arange(len(rows)), te)
    words = [(r[4] + " " + r[5]).lower().replace("’", "'").split() for r in rows]
    assert all(len(a) == 64 for a in words)
    return rows, words, tr, te


def prepare():
    rows, w, tr, te = corpus()
    freq = collections.Counter(t for i in tr for t in w[i])
    vocab = ["<unk>"] + [t for t, n in freq.most_common(V - 1)]
    assert len(vocab) == V
    ids = {t: i for i, t in enumerate(vocab)}
    tokens = np.array([[ids.get(t, 0) for t in v] for v in w], dtype="uint16")
    np.savez("tokens.npz", train=tokens[tr], test=tokens[te], tr=tr, te=te)
    pathlib.Path("vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    print(
        "training and test windows",
        len(tr),
        len(te),
        "unknown rates",
        *(float((tokens[ix] == 0).mean()) for ix in (tr, te)),
    )


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.lstm = nn.LSTM(D, H, batch_first=True)
        self.head = nn.Linear(H, HEAD + N)
        self.proj = nn.Linear(H, 64)
        self.tail = nn.Parameter(torch.randn(N, GROUP, 64) * 0.05)
        self.bias = nn.Parameter(torch.zeros(N, GROUP))
        self.drop = nn.Dropout(0.18)

    def states(self, x):
        return self.drop(self.lstm(self.drop(self.emb(x)))[0]).flatten(0, 1)

    def loss(self, x, y):
        h = self.states(x)
        g = (y - HEAD) // GROUP
        mask = g >= 0
        val = F.cross_entropy(self.head(h), torch.where(mask, HEAD + g, y), reduction="sum")
        # Group tail targets so each projection is a compact matrix multiply.
        keys, order = g[mask].sort()
        feat = self.proj(h[mask])[order]
        target = y[mask][order] % GROUP
        sizes = torch.bincount(keys, minlength=N).tolist()
        logits = torch.cat(
            [z @ self.tail[j].T + self.bias[j] for j, z in enumerate(feat.split(sizes))]
        )
        return (val + F.cross_entropy(logits, target, reduction="sum")) / len(y)

    def logprobs(self, h):
        head = F.log_softmax(self.head(h), 1)
        tail = F.linear(self.proj(h), self.tail.flatten(0, 1), self.bias.flatten()).view(
            -1, N, GROUP
        )
        return torch.cat(
            (head[:, :HEAD], (head[:, HEAD:, None] + F.log_softmax(tail, 2)).flatten(1)), 1
        )


def save(m, name="base.npz"):
    np.savez(name, **{k: v.detach().numpy() for k, v in m.state_dict().items()})


def load(path="base.npz"):
    m = LM()
    with np.load(path) as d:
        m.load_state_dict({k: torch.tensor(d[k]) for k in d})
    return m.eval()


def train(epochs):
    pathlib.Path("cache").mkdir(exist_ok=True)
    prepare()
    torch.manual_seed(181)
    a = torch.tensor(np.load("tokens.npz")["train"], dtype=torch.long)
    m = LM()
    opt = torch.optim.AdamW(m.parameters(), lr=0.004, weight_decay=0.01)
    for ep in range(epochs):
        opt.param_groups[0]["lr"] = [0.004, 0.004, 0.003, 0.002, 0.0015, 0.001, 0.0008, 0.0006][
            min(ep, 7)
        ]
        start = time.monotonic()
        total = count = 0
        for j, ix in enumerate(torch.randperm(len(a)).split(96)):
            x = a[ix]
            loss = m.loss(x[:, :-1], x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
            total += float(loss.detach()) * len(ix)
            count += len(ix)
            if j in (9, 99, 299) or count == len(a):
                print(
                    "epoch",
                    ep + 1,
                    "windows",
                    count,
                    "mean nll",
                    round(total / count, 5),
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        if ep == 0:
            save(m, "cache/first.npz")
        save(m)


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
