"""Paired block bootstrap for the fixed run. Estimates sampling variation only."""

import json
from pathlib import Path

import numpy as np

a = np.load("scores.npz")
te = a["test_rows"]
corpus = json.loads(Path("../readings/passages.json").read_text())
group = np.array([p[0] for p in corpus])
methods = ["base", "fixed", "shared", "isolated", "disconnect"]
deltas = np.column_stack([a["linked"].astype(float) - a[name] for name in methods])
test = np.full(len(corpus), -1, int)
test[te] = np.arange(len(te))
rng = np.random.default_rng(940)
sums = np.zeros((4000, len(methods) + 1))
nblocks = 0
for work in np.unique(group):
    ix = np.flatnonzero(group == work)
    blocks = []
    for piece in np.array_split(ix, max(5, len(ix) // 10)):
        ids = test[piece]
        if all(ids < 0):
            continue
        assert min(ids) >= 0
        blocks.append([*deltas[ids].sum(0), len(ids)])
    nblocks += len(blocks)
    b = np.array(blocks)
    for i in range(0, len(sums), 100):
        sums[i : i + 100] += b[rng.integers(len(b), size=(100, len(b)))].sum(1)
assert abs(sums[:, -1].mean() - len(te)) < 10


def change(x):
    return 100 * np.expm1(x)


lo, hi = np.percentile(change(sums[:, :-1] / sums[:, [-1]]), [2.5, 97.5], axis=0)
print("Stratified paired block resampling:", nblocks, "blocks, 4000 draws")
print("Percent change in perplexity with linked memories (negative means lower)")
for k, mid, l, h in zip(methods, change(deltas.mean(0)), lo, hi):
    print(f"{k:12} {mid:+.4f}% [{l:+.4f}, {h:+.4f}]")
