"""A second interleaved split. Compare the learned refinement to its fixed target."""

from refine import update
from text import dataset, fit, ROOT, norm
from peers import cases
import numpy as np
import torch, json


def compare():
    torch.set_num_threads(2)
    rows, terms, _ = dataset()
    train = [i for i in range(len(rows)) if i % 5 != 3]
    choices = cases(rows, 3, 1798)
    net, nums, _ = fit(rows, terms, train, 8, seed=217)
    train = torch.tensor(train)
    base = torch.zeros(len(rows), 64)
    with torch.no_grad():
        for idx in train.split(512):
            base[idx] = net.encode(torch.from_numpy(nums[idx]).flatten(1))
    assert set(net.links[train].flatten().tolist()) <= set(train.tolist())
    update(net, base, train)
    with torch.no_grad():
        bank = torch.zeros((len(rows), 4, 64))
        for ix in torch.from_numpy(choices[:, 0]).split(512):
            z = base[ix]
            context = base[net.links[ix, 1:]].sum(1)
            bank[ix, 0] = z
            bank[ix, 1] = norm(z + 0.18 * context)
            bank[ix, 2] = norm(z + context)
            bank[ix, 3] = net.linked(z, ix)
        results = []
        for ids in np.array_split(choices, 100):
            query = net.encode(torch.from_numpy(nums[ids[:, 0] + 1]).flatten(1))
            scores = (query[:, None, None, :] * bank[ids]).sum(-1)
            winners = scores == scores.amax(1, keepdim=True)
            results.append((winners[:, 0].double() / winners.sum(1)).numpy())
        scores = np.concatenate(results, 0)
        report = dict(
            n=len(scores),
            seed=217,
            query_fold=3,
            candidates_seed=1798,
            **dict(
                zip(
                    ["shared", "fixed_target", "equal_weight", "refined"],
                    scores.mean(0).tolist(),
                )
            )
        )
        print(report)
        (ROOT / "replicate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    compare()
