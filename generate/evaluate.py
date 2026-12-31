"""Evaluate on every position without sampling penalties or lookahead."""

import json
import math
import pathlib
import sys

import numpy as np
import torch

from base import H, L, load
from memory import Network, batch, likelihood, nll, tensors


def read(mode):
    d = np.load("cache/" + mode + ".npz")
    model = Network(len(d["local"]))
    with torch.no_grad():
        model.shared.copy_(torch.tensor(d["shared"]))
        model.bias.copy_(torch.tensor(d["bias"]))
        model.local.weight.copy_(torch.tensor(d["local"]))
    return model.eval()


@torch.no_grad()
def evaluate():
    lstm = load()
    pos, f, _, train, target = tensors("test")
    tokens = np.load("tokens.npz")
    x = torch.tensor(tokens["test"], dtype=torch.long)
    # Evaluate all next-word log likelihoods and the exact top choice after 32 words.
    ll = []
    mid = []
    for block in x.split(128):
        ll.append(likelihood(lstm, block))
        h = lstm.states(block[:, :32]).reshape(len(block), 32, H)[:, -1]
        mid.append(lstm.logprobs(h).exp().numpy())
    base = torch.cat(ll).numpy()
    mid = np.concatenate(mid)
    prob = mid
    del mid
    midix = np.arange(len(x)) * L + 31
    models = {k: read(k) for k in ["linked", "isolated", "shared"]}
    losses = {"base": -base}
    predicted = {"base": prob.argmax(1)}
    fixtures = []

    for mode in ("fixed", "shared", "isolated", "linked", "disconnect"):
        parts = []
        first = []
        mass = 0.0
        for start in range(0, len(base), 4096):
            ix = np.arange(start, min(start + 4096, len(base)))
            ids, feat, mask, match, lp = batch((pos, f, base, train, target), ix)
            if mode == "fixed":
                g = 0.25 * mask / mask.sum(1, keepdim=True).clamp_min(1)
            else:
                model = models["linked" if mode == "disconnect" else mode]
                g = model.gates(
                    ids,
                    feat,
                    mask,
                    0 if mode in ("isolated", "disconnect") else 0.35,
                    4,
                    mode != "shared",
                )
            parts.append(nll(g, match, lp).numpy())
            s = g.sum(1)
            mass += float((s / (1 + s)).sum())
            midlocal = np.flatnonzero(ix % L == 31)
            rows = ix[midlocal] // L
            z = prob[rows].copy()
            neighbours = pos[ix[midlocal]]
            cand = train[neighbours + 1]
            np.add.at(z, (np.arange(len(rows))[:, None], cand), g.numpy()[midlocal])
            first.extend(z.argmax(1))
            if mode == "linked":
                z /= z.sum(1, keepdims=True)
                for i, r in enumerate(rows):
                    if r % 251 == 0:
                        top = np.argsort(-z[i])[:8]
                        fixtures.append(
                            dict(
                                words=x[r, :32].tolist(),
                                peers=[int(p) for p in neighbours[i] if p >= 0],
                                ids=top.tolist(),
                                weights=z[i, top].tolist(),
                                base=prob[r, top].tolist(),
                                share=float(1 - 1 / (1 + s[midlocal[i]])),
                            )
                        )
        losses[mode] = np.concatenate(parts)
        predicted[mode] = np.array(first)
        print(mode, "mean memory share", round(mass / len(base), 5), flush=True)
    rows = json.loads(pathlib.Path("../readings/passages.json").read_text())
    groups = np.array([rows[i][0] for i in tokens["te"]])
    results = {
        "windows": len(x),
        "predictions": len(target),
        "unknown": int((target == 0).sum()),
        "matched": int(sum(pos[:, 0] >= 0)),
    }
    for name in ["all"] + list(dict.fromkeys(groups)):
        ix = np.arange(len(groups)) if name == "all" else np.flatnonzero(groups == name)
        block = {}
        for mode, nllvec in losses.items():
            n = nllvec.reshape(-1, L)[ix].mean(dtype=float)
            correct = int(np.sum(predicted[mode][ix] == target[midix[ix]]))
            block[mode] = dict(
                nll=n, perplexity=math.exp(n), hits=correct, midpoint_accuracy=correct / len(ix)
            )
        results[name] = dict(windows=len(ix), modes=block)
    results["changed_at_midpoint"] = int(np.sum(predicted["base"] != predicted["linked"]))
    results["changed_disconnected"] = int(np.sum(predicted["disconnect"] != predicted["linked"]))
    if "--check" not in sys.argv:
        np.savez_compressed(
            "scores.npz",
            **{k: v.reshape(-1, L).mean(1) for k, v in losses.items()},
            **{"prediction_" + k: v for k, v in predicted.items()},
            test_rows=tokens["te"],
        )
    if "--check" in sys.argv:
        old = json.loads(pathlib.Path("metrics.json").read_text())
        for mode, entry in results["all"]["modes"].items():
            assert abs(entry["nll"] - old["all"]["modes"][mode]["nll"]) < 1e-5
            assert (
                abs(entry["midpoint_accuracy"] - old["all"]["modes"][mode]["midpoint_accuracy"])
                < 1e-4
            )
        print("Matched all six evaluation settings.")
        return
    pathlib.Path("fixtures.json").write_text(json.dumps(fixtures))
    pathlib.Path("metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    evaluate()
