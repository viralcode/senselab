"""Exploratory second stage. Keep passage memories close to a local context target."""

from text import dataset, fit, Network, norm, OUT, ROOT
from peers import cases, evaluate
import numpy as np
import torch, json, sys


def update(net, base, train):
    torch.manual_seed(472)
    net.bounded = True
    net.table.requires_grad_(False)
    opt = torch.optim.SparseAdam(net.memory.parameters(), lr=0.065)
    for epoch in range(6):
        errors = []
        for ix in train[torch.randperm(len(train))].split(1024):
            z = base[ix]
            # A boundary points back at this window. Held-out neighbors never contribute.
            peers = base[net.links[ix, 1:]]
            target = norm(z + 0.18 * peers.sum(1))
            pred = net.linked(z, ix)
            loss = (pred - target).square().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            errors.append(loss.item())
        print("refinement", epoch + 1, np.mean(errors), flush=True)


def evaluate_refinement():
    rows, terms, _ = dataset()
    train = [i for i in range(len(rows)) if i % 5 != 1]
    choices = cases(rows)
    net, nums, _ = fit(rows, terms, train, 8)
    train = torch.tensor(train)
    base = torch.zeros(len(rows), 64)
    with torch.no_grad():
        for idx in train.split(512):
            base[idx] = net.encode(torch.from_numpy(nums[idx]).flatten(1))
    assert set(net.links[train].flatten().tolist()) <= set(train.tolist())
    original = evaluate(net, nums, choices)
    net.bounded = True
    capped = evaluate(net, nums, choices)
    update(net, base, train)
    final = evaluate(net, nums, choices)
    stats = dict(
        n=len(final),
        shared=original[:, 0].mean(),
        uncapped=original[:, 1].mean(),
        bounded=capped[:, 1].mean(),
        refined=final[:, 1].mean(),
    )
    print(stats, flush=True)
    (ROOT / "refine.json").write_text(json.dumps(stats, indent=2) + "\n")


def deploy():
    from corpus import rows

    data = rows()
    n = len(data)
    adj = torch.tensor(
        [
            [i]
            + [j if 0 <= j < n and data[j][:2] == r[:2] else i for j in (i - 1, i + 1)]
            for i, r in enumerate(data)
        ]
    )
    state = torch.load(OUT / "passages.pt", weights_only=True, map_location="cpu")
    net = Network(len(state["table.weight"]), n, adj)
    net.load_state_dict(state)
    with np.load(OUT / "text.npz") as f:
        package = {k: f[k] for k in f.files}
    base = torch.from_numpy(package["base"])
    train = torch.arange(n)
    update(net, base, train)
    with torch.no_grad():
        package["memory"] = torch.cat(
            [net.linked(base[ix], ix) for ix in train.split(512)]
        ).numpy()
    np.savez(OUT / "refined.npz", **package)
    torch.save(net.state_dict(), OUT / "refined.pt")


if __name__ == "__main__":
    torch.set_num_threads(2)
    if "--deploy" in sys.argv:
        deploy()
    else:
        evaluate_refinement()
