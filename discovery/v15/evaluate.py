"""Independent online PyTorch controls trained on the transcripts produced by benchmark.js."""

import torch, json, time
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "work"
worlds = [
    "physics",
    "switches",
    "grammar",
    "ecosystem",
    "objects",
    "cooperation",
    "changing",
]
torch.set_num_threads(4)


class Control(nn.Module):
    # Independent replicas along axis zero. Nothing is learned across episodes.
    def __init__(self, seeds, kind):
        super().__init__()
        self.kind = kind
        self.gens = [torch.Generator().manual_seed(9100 + i) for i in seeds]

        def w(shape, scale=0.25, mean=0):
            return nn.Parameter(
                torch.stack(
                    [torch.randn(*shape, generator=g) * scale + mean for g in self.gens]
                )
            )

        if kind == "dense":
            self.w = w((22, 25), 0.15)
            self.read = w((25, 1), 0.16)
        else:
            self.emb = w((22, 8), 0.32)
            self.token = w((1, 8), 0.35)
            self.qkv = w((8, 24))
            self.out = w((8, 8))
            self.ff = w((8, 8))
            self.ff2 = w((8, 8))
            self.gamma = w((2, 1, 8), 0, 1)
            self.beta = w((2, 1, 8), 0)
            self.read = w((8, 1))
        self.bias = w((1,), 0)

    def forward(self, x):
        if self.kind == "dense":
            return (torch.tanh(x @ self.w) @ self.read).squeeze(-1) + self.bias
        n, m, _ = x.shape
        h = self.emb[:, None] + x.unsqueeze(-1) * self.token[:, None]

        def norm(h, i):
            return (
                F.layer_norm(h, (8,)) * self.gamma[:, i, None] + self.beta[:, i, None]
            )

        q, k, v = (
            (norm(h, 0) @ self.qkv[:, None])
            .reshape(n, m, 22, 3, 2, 4)
            .permute(3, 0, 1, 4, 2, 5)
        )
        # Only the last (constant) token supplies the readout. One attention layer.
        attn = ((q[:, :, :, -1:, :] @ k.transpose(-1, -2)) * 0.5).softmax(-1)
        a = (attn @ v).reshape(n, m, 8)
        y = h[:, :, -1, :] + a @ self.out
        y = y + F.gelu(norm(y[:, :, None], 1).squeeze(2) @ self.ff) @ self.ff2
        return (y @ self.read).squeeze(-1) + self.bias


def control(data, kind):
    mod = Control([d["seed"] for d in data], kind)
    count = sum(p.numel() for p in mod.parameters()) // len(data)
    print(kind, count, flush=True)
    opt = torch.optim.AdamW(mod.parameters(), lr=0.012 if kind == "dense" else 0.007)
    raw = torch.arange(64)[:, None].bitwise_right_shift(torch.arange(6)) % 2 * 2.0 - 1
    features = torch.cat(
        [
            raw,
            *[
                0.55 * raw[:, i : i + 1] * raw[:, j : j + 1]
                for i in range(6)
                for j in range(i)
            ],
            torch.ones(64, 1),
        ],
        -1,
    )
    obs = torch.tensor([d["log"] for d in data])
    tests = features[torch.tensor([d["xs"] for d in data])]
    gen = torch.Generator().manual_seed(190)
    checkpoints = {v["n"]: i for i, v in enumerate(data[0]["tests"])}
    for t in range(72):
        indices = (
            [t]
            if not t
            else [
                t,
                t - 1 - int(torch.randint(min(12, t), (1,), generator=gen)),
                int(torch.randint(t, (1,), generator=gen)),
            ]
        )
        for j in indices:
            x, y, r = obs[:, j].T
            p = mod(features[x.long()][:, None]).squeeze(1).sigmoid()
            prob = 1 - r + (2 * r - 1) * p
            loss = F.binary_cross_entropy(prob, y, reduction="sum")
            opt.zero_grad()
            loss.backward()
            opt.step()
        if t + 1 in checkpoints:
            with torch.no_grad():
                scores = torch.cat(
                    [mod(v).sigmoid() for v in tests.split(3, 1)], 1
                ).tolist()
            for d, s in zip(data, scores):
                d["tests"][checkpoints[t + 1]]["predictions"][kind] = s
    return count


def score(t, k):
    p = np.asarray(t["predictions"][k])
    y = np.asarray(t["truth"])
    return [
        np.mean((p - y) ** 2),
        np.mean((p >= 0.5) == y),
        np.abs(np.diff((p - y).reshape(-1, 2), axis=1)).mean(),
    ]


def report(data, counts):
    keys = list(data[0]["tests"][0]["predictions"])
    results = {
        "columns": ["brier", "accuracy", "paired_effect_MAE"],
        "parameters": counts,
    }
    final = {}
    for policy in ["active", "random"]:
        rows = [d for d in data if d["policy"] == policy]
        assert len(rows) == 210
        vals = np.array(
            [[[score(t, k) for k in keys] for t in d["tests"]] for d in rows]
        )
        avg = vals.mean(0)
        final[policy] = vals[:, -1].reshape(30, 7, len(keys), 3)
        res = {
            "curves": {
                t["n"]: {k: v.tolist() for k, v in zip(keys, a)}
                for t, a in zip(rows[0]["tests"], avg)
            }
        }
        res["worlds"] = {
            w: {k: m.tolist() for k, m in zip(keys, v)}
            for w, v in zip(worlds, final[policy].mean(0))
        }
        res["networks"] = {
            kind: sum(e["kind"] == kind for d in rows for e in d["events"])
            for kind in ["proposed", "kept", "rejected"]
        }
        res["networks"]["mean_active"] = np.mean([d["counts"]["full"] for d in rows])
        results[policy] = res
        print(
            policy,
            res["networks"],
            {k: round(v[0], 4) for k, v in res["curves"][72].items()},
            flush=True,
        )
    rng = np.random.default_rng(128)

    def paired(a, b):
        d = (a - b).mean(1)
        boot = d[rng.integers(len(d), size=(4000, len(d)))].mean(1)
        return [d.mean(0).tolist(), *np.quantile(boot, [0.025, 0.975], axis=0).tolist()]

    i = keys.index("full")
    results["paired_full_minus"] = {
        k: paired(final["active"][:, :, i], final["active"][:, :, j])
        for j, k in enumerate(keys)
        if k != "full"
    }
    results["paired_full_minus"]["random_policy"] = paired(
        final["active"][:, :, i], final["random"][:, :, i]
    )
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    data = [json.loads(line) for line in (W / "v15.jsonl").read_text().splitlines()]
    assert len(data) == 420
    start = time.monotonic()
    counts = {k: control(data, k) for k in ["dense", "transformer"]}
    report(data, counts)
    print("Seconds", time.monotonic() - start)
