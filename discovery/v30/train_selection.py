"""Train a small conditional update to the shipped byte decoder.

Only the low-rank deltas and three binary planning decisions are fitted.
Prompts and test examples never enter this training step.
"""
import base64
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


def target(two, high, distinct):
    """Reference programs for the training step, excluded from the HTML."""
    op = ">" if high else "<"
    if two:
        skip = "x != first and " if distinct else ""
        return f"""def solve(data):
    first = second = None
    for x in data:
        if first is None or x {op} first:
            first, second = x, first
        elif {skip}(second is None or x {op} second):
            second = x
    return second
"""
    limit = "min" if high else "max"
    skip = "        if x in best:\n            continue\n" if distinct else ""
    return f"""def solve(data, k):
    if k < 1 or k > len(data):
        return None
    best = []
    for x in data:
{skip}        if len(best) < k:
            best.append(x)
        else:
            limit = {limit}(best)
            if x {op} limit:
                best[best.index(limit)] = x
    return {limit}(best) if len(best) == k else None
"""


def unpack(pair):
    scale, raw = pair
    return (
        torch.frombuffer(bytearray(base64.b64decode(raw)), dtype=torch.int8).float()
        * scale
    )


def pack(tensor):
    tensor = tensor.detach()
    scale = max(1e-8, float(tensor.abs().max())) / 127
    return [
        scale,
        base64.b64encode(
            (tensor / scale).round().to(torch.int8).numpy().tobytes()
        ).decode(),
    ]


def fit():
    torch.manual_seed(3072)
    torch.set_num_threads(3)
    original = (ROOT / "bytes.json").read_text()
    model = json.loads(original)
    w = {key: unpack(v) for key, v in model["weights"].items()}
    embedding = w["embed.weight"].reshape(257, 12)
    layers = [("read", 216, 80), ("mix", 80, 80), ("emit", 80, 257)]
    deltas = {}
    rank = 8
    for name, n, m in layers:
        w[name + ".weight"] = w[name + ".weight"].reshape(m, n)
        deltas[name + ".down.weight"] = torch.nn.Parameter(torch.randn(rank, n) * 0.025)
        deltas[name + ".up.weight"] = torch.nn.Parameter(torch.zeros(m, rank))
    # One learnable base vector plus additive effects. No per-program key.
    deltas["controls"] = torch.nn.Parameter(torch.randn(4, 48) * 0.15)
    features, labels, contexts = [], [], []
    for flags in product((False, True), repeat=3):
        code = target(*flags)
        compile(code, "target", "exec")
        prefix = [256] * 12
        for i, b in enumerate([*code.encode(), 256]):
            pos = [math.sin(i / 1.45**j) for j in range(12)] + [
                math.cos(i / 1.45**j) for j in range(12)
            ]
            contexts.append([*embedding[prefix[-12:]].flatten().tolist(), *pos])
            features.append([1] + [1 if v else -1 for v in flags])
            labels.append(b)
            prefix.append(b)
    X = torch.tensor(contexts)
    A = torch.tensor(features, dtype=torch.float32)
    Y = torch.tensor(labels)

    def predict(params):
        h = torch.cat([X, 6 * F.normalize(A @ params["controls"])], dim=1)
        for name, _, _ in layers:
            update = F.linear(
                F.linear(h, params[name + ".down.weight"]), params[name + ".up.weight"]
            )
            h = F.linear(h, w[name + ".weight"], w[name + ".bias"]) + update
            if name != "emit":
                h = F.relu(h)
        return h

    opt = torch.optim.AdamW(deltas.values(), lr=0.02)
    for epoch in range(1400):
        logits = predict(deltas)
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 100 == 0 or epoch == 1399:
            with torch.no_grad():
                packed = {k: pack(v) for k, v in deltas.items()}
                q = predict(
                    {k: unpack(v).reshape(deltas[k].shape) for k, v in packed.items()}
                )
                worst = float(q.softmax(-1)[torch.arange(len(Y)), Y].min())
                print(
                    epoch,
                    round(float(loss.detach()), 5),
                    int((q.argmax(-1) != Y).sum()),
                    round(worst, 4),
                    flush=True,
                )
                if worst > 0.92:
                    break
    if worst <= 0.8:
        raise RuntimeError("Quantized decoder needs more training.")
    export = dict(
        parent=hashlib.sha256(original.encode()).hexdigest(),
        rank=rank,
        parameters=sum(v.numel() for v in deltas.values()),
        targets=8,
        positions=len(Y),
        weights=packed,
    )
    (ROOT / "selection.json").write_text(
        json.dumps(export, separators=(",", ":")) + "\n"
    )
    print(export["parameters"], "parameters for", len(Y), "next-byte positions")


if __name__ == "__main__":
    fit()
