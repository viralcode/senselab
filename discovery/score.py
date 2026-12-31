"""Only now open the relation keys. All assignments must already exist."""

import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    homogeneity_score,
    completeness_score,
)

W = Path("work")
models = [
    "lexical",
    "isolated",
    "connected",
    "cut",
    "hybrid",
    "auto_lexical",
    "auto_isolated",
    "auto_connected",
    "auto_hybrid",
]
groups = {m: np.array(json.load(open(W / (m + ".groups")))) for m in models}
labels = np.array(json.load(open(W / "score-only.json")))
counts = np.unique(labels, return_counts=True)[1]
n = len(labels)
report = dict(
    n=n,
    reference_relations=len(counts),
    random_match=float((counts * (counts - 1)).sum() / n / (n - 1)),
)
gold = np.fromfile(W / "blind.tags", "B")
offset = 0
ordered = unordered = 0
for words, pair in zip(
    json.load(open(W / "blind.tokens.json")),
    json.load(open(W / "pairs.json")),
    strict=True,
):
    row = gold[offset : offset + len(words)]
    offset += len(words)
    spans = []
    for k in (1, 3):
        pos = np.where((row == k) | (row == k + 1))[0]
        spans.append([int(pos.min()), int(pos.max())])
    ordered += int(pair == spans)
    unordered += int(sorted(pair) == sorted(spans))
report["mentions"] = {"both_ordered": ordered, "both_either_order": unordered}
assign = {}
hits = {}
for m in models:
    g = groups[m]
    adj = np.fromfile(W / (m + ".knn"), "f").reshape(n, 15, 2)
    nn = adj[:, :, 0].astype(int)
    assert not (nn == np.arange(n)[:, None]).any()
    other = np.load(W / (m + ".novel.npy"))
    hit = labels[nn] == labels[:, None]
    near = labels[other] == labels
    hits[m] = np.stack([hit[:, 0], near], axis=1).astype(int)
    assign[m] = np.column_stack((g, nn[:, 0], other)).astype("i4")
    report[m] = dict(
        clusters=int(len(np.unique(g))),
        singletons=int((np.unique(g, return_counts=True)[1] == 1).sum()),
        top1=int(hit[:, 0].sum()),
        top1_rate=float(hit[:, 0].mean()),
        different_phrase=int(near.sum()),
        different_phrase_rate=float(near.mean()),
        precision5=float(hit[:, :5].mean()),
        ARI=adjusted_rand_score(labels, g),
        AMI=adjusted_mutual_info_score(labels, g),
        homogeneity=homogeneity_score(labels, g),
        completeness=completeness_score(labels, g),
    )
for m in ("isolated", "lexical", "cut"):
    diff = hits["connected"] - hits[m]
    report["connected-vs-" + m] = dict(
        wins=(diff > 0).sum(0).tolist(), losses=(diff < 0).sum(0).tolist()
    )
np.savez_compressed("assignments.npz", **assign)
Path("metrics.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
