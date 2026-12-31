"""Structural self-supervision, with no relation names or IDs."""

from pathlib import Path
import base64
import json
import time
import collections
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
W = Path("work")
D = 80
V = 16384
K = 5


def inputs(split):
    def a(k, typ, n):
        y = np.fromfile(W / (split + k), typ).reshape(-1, n)
        return torch.from_numpy(y).to(torch.float32 if typ == "f" else torch.long)

    return a("I", "H", 64), a("V", "f", 64), a("index", "I", K), a("score", "f", K)


class Memory(nn.Module):
    def __init__(self, link):
        super().__init__()
        self.link = link
        self.table = nn.EmbeddingBag(V, D, mode="sum", padding_idx=0)
        nn.init.normal_(self.table.weight, std=0.35)
        self.table.weight.data[0].zero_()
        self.gate = nn.Linear(D, D)
        self.proj = nn.Linear(D, D)

    def local(self, ids, weights):
        return torch.tanh(self.table(ids, per_sample_weights=weights))

    def message(self, h, peer, s):
        a = s.square()
        a = a / (a.sum(1, keepdim=True) + 0.08)
        mean = (a.unsqueeze(-1) * peer).sum(1)
        return (mean - h * a.sum(1, keepdim=True)) * (0.6 * torch.sigmoid(self.gate(h)))

    def out(self, h, peers, s):
        if self.link:
            h = h + self.message(h, peers, s)
        return F.normalize(self.proj(h), dim=-1)

    def forward(self, data, b):
        i, w, r, s = data
        ids = i[b]
        v = w[b]
        v = F.dropout(v, p=0.23, training=self.training)
        h = self.local(ids, v)
        peer = None
        if self.link:
            f = r[b].flatten()
            peer = self.local(i[f], w[f]).view(len(b), K, D)
        return self.out(h, peer, s[b])

    @torch.no_grad()
    def infer(self, data, cut=False):
        i, v, r, s = data
        h = self.local(i, v)
        return F.normalize(self.proj(h), dim=-1) if cut else self.out(h, h[r], s)


def pack(t):
    a = np.ascontiguousarray(t.detach().numpy(), dtype="<f4")
    return [a.shape, base64.b64encode(a.tobytes()).decode()]


def run(link, epochs=6):
    label = "connected" if link else "isolated"
    torch.manual_seed(131)
    rng = np.random.default_rng(211)
    net = Memory(link)
    data = inputs("learn")
    target = np.array(json.load(open(W / "target.json")))
    groups = collections.defaultdict(list)
    for i, j in enumerate(target):
        groups[j].append(i)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.002, fused=True)
    start = time.time()
    for epoch in range(epochs):
        loss_sum = choices = 0
        opt.param_groups[0]["lr"] = 0.006 * (0.96 - 0.8 * epoch / epochs)
        other = np.arange(len(target))
        for bucket in groups.values():
            if len(bucket) > 1:
                u = rng.permutation(bucket)
                other[u] = np.roll(u, 1)
        keep = rng.random(len(target)) < 0.75
        other[~keep] = np.arange(len(target))[~keep]
        for b in torch.from_numpy(rng.permutation(len(target))).split(448):
            c = torch.from_numpy(other[b.numpy()])
            embedded = net(data, torch.cat((b, c)))
            x, y = embedded.chunk(2)
            logits = x @ y.T / 0.085
            labels = torch.arange(len(b))
            same = torch.from_numpy(
                target[b.numpy(), None] == target[b.numpy()][None, :]
            )
            same.fill_diagonal_(False)
            logits = logits.masked_fill(same, -1e4)
            loss = (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
            ) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            loss_sum += float(loss.detach()) * len(b)
            choices += int((logits.argmax(1) == labels).sum())
        print(
            label,
            epoch + 1,
            "partner swaps",
            int((other != np.arange(len(target))).sum()),
            "nll",
            round(loss_sum / len(target), 4),
            "batch hits",
            choices,
            "seconds",
            round(time.time() - start, 1),
            flush=True,
        )
    np.savez(
        label + ".npz", **{k: v.detach().numpy() for k, v in net.state_dict().items()}
    )
    if link:
        h = net.local(data[0][:18], data[1][:18])
        z = net.out(h[:1], h[1:6][None], data[3][:1])
        grad = torch.autograd.grad(z[0, 0], h)[0].norm(dim=1)
        print("diagnostic derivative norms", grad.tolist())
        assert grad[0] > 0 and grad[1:6].sum() > 0 and grad[6:].sum() == 0
        params = {k: pack(v) for k, v in net.state_dict().items()}
        params["idf"] = pack(torch.from_numpy(np.fromfile(W / "idf", "f")))
        Path("encoder.js").write_text(
            "globalThis.relationWeights="
            + json.dumps(params, separators=(",", ":"))
            + ";\n"
        )


if __name__ == "__main__":
    run(True)
    run(False)
