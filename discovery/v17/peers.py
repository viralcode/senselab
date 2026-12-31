"""Can a new text recover its preceding memory among 16 from the same edition?"""

from text import dataset, fit, ROOT, OUT
from collections import defaultdict
import json
import torch
import numpy as np
from pathlib import Path


def cases(rows, fold=1, seed=1797):
    # Each candidate is the predecessor of some excluded passage. All are
    # equally likely to be the target and share the same missing-neighbor pattern.
    groups = defaultdict(list)
    for i in range(fold, len(rows), 5):
        if rows[i][:2] == rows[i - 1][:2]:
            groups[tuple(rows[i][:2])].append(i - 1)
    rng = np.random.default_rng(seed)
    arrays = []
    for key, group in groups.items():
        if len(group) < 16:
            continue
        a = np.array(group)
        # Non-zero cyclic offsets from a random order, distinct within each row.
        rng.shuffle(a)
        offsets = rng.choice(len(a) - 1, 15, replace=False) + 1
        arrays.append(np.stack([a, *[np.roll(a, k) for k in offsets]], axis=1))
    candidates = np.vstack(arrays)
    assert (candidates % 5 == fold - 1).all()
    return candidates


@torch.no_grad()
def evaluate(net, nums, choices):
    prev = choices[:, 0]
    query = torch.cat(
        [
            net.encode(torch.from_numpy(nums[i + 1]).flatten(1))
            for i in np.array_split(prev, 100)
        ]
    )
    # Put the context-free and adapted memories on the same scale.
    bank = torch.zeros((len(nums), 2, 64))
    for i in np.array_split(prev, 100):
        raw = net.encode(torch.from_numpy(nums[i]).flatten(1))
        bank[i, 0] = raw
        bank[i, 1] = net.linked(raw, torch.from_numpy(i))
    results = []
    for j, ids in enumerate(np.array_split(np.arange(len(prev)), 100)):
        scores = (bank[choices[ids]] * query[ids, None, None, :]).sum(-1)
        winners = scores == scores.amax(1, keepdim=True)
        results.append((winners[:, 0].double() / winners.sum(1)).numpy())
    return np.concatenate(results, 0)


if __name__ == "__main__":
    import os

    torch.set_num_threads(int(os.getenv("PEER_THREADS", "2")))
    rows, terms, _ = dataset()
    train = [i for i in range(len(rows)) if i % 5 != 1]
    choices = cases(rows)
    summary = dict(n=len(choices), seed=160, choices_seed=1797)
    for kind in ["adjacent", "self", "shuffled"]:
        print(kind, flush=True)
        net, nums, _ = fit(rows, terms, train, 8, kind)
        assert set(net.links[train].flatten().tolist()) <= set(train)
        acc = evaluate(net, nums, choices)
        summary[kind] = dict(
            shared=float(acc[:, 0].mean()), adapted=float(acc[:, 1].mean())
        )
        print(summary[kind], flush=True)
        np.save(OUT / (kind + ".npy"), acc)
        del net, nums
    (ROOT / "peers.json").write_text(json.dumps(summary, indent=2) + "\n")
