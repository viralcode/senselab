"""Joint pointers for two starts, two conditional ends and token-level auxiliary supervision."""

from baseline import torch, W, Path, json, np
from train import nn, F, pack, time


def data(split):
    x = torch.from_numpy(
        np.fromfile(W / (split + ".span"), "H").reshape(-1, 36, 8)
    ).long()
    tags = torch.full(x.shape[:2], -100)
    tags[x[:, :, 0] > 0] = torch.from_numpy(
        np.fromfile(W / (split + ".tags"), "B")
    ).long()
    pos = torch.arange(36)
    spans = []
    for k in [1, 3]:
        mask = (tags == k) | (tags == k + 1)
        spans.extend([(tags == k).long().argmax(1), (mask * pos).amax(1)])
    return x, tags, torch.stack(spans, 1)


class Pointers(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16384, 48, padding_idx=0)
        self.conv = nn.ModuleList(
            [nn.Conv1d(48, 48, 5, padding=2 * d, dilation=d) for d in [1, 1, 2, 3]]
        )
        self.norm = nn.ModuleList([nn.LayerNorm(48) for _ in self.conv])
        self.route = nn.Linear(48, 4)
        self.experts = nn.Linear(48, 4 * 16)
        self.shared = nn.Linear(48, 16)
        self.out = nn.Linear(80, 4 + 5 + 6 * 16)
        self.dist = nn.Parameter(torch.zeros(3, 71))

    def forward(self, x):
        valid = x[:, :, 0] != 0
        if self.training:
            x = x.clone()
            x[:, :, :3] *= torch.rand(*x.shape[:2], 1) > 0.19
        h = self.emb(x).sum(2) * 0.35
        for c, n in zip(self.conv, self.norm):
            v = c(h.transpose(1, 2)).transpose(1, 2)
            h = n(h + F.dropout(F.relu(v), 0.18, self.training)) * valid.unsqueeze(2)
        logits = self.route(h)
        top = logits.topk(2, dim=-1)
        gate = torch.zeros_like(logits).scatter_(
            -1, top.indices, top.values.softmax(-1)
        )
        experts = F.relu(self.experts(h)).unflatten(-1, (4, 16))
        e = (gate.unsqueeze(-1) * experts).sum(-2)
        hidden = torch.cat([h, F.relu(self.shared(h)), e], -1)
        y = self.out(F.dropout(hidden, 0.15, self.training))
        a, b, c, d = y[:, :, :4].unbind(2)
        q, k = y[:, :, 9:].view(*x.shape[:2], 2, 3, 16).permute(2, 0, 3, 1, 4)
        i = torch.arange(x.size(1))
        delta = i[None, :] - i[:, None]
        u, v, w = ((q @ k.transpose(-1, -2)) * 0.25 + self.dist[:, delta + 35]).unbind(
            1
        )
        mask = valid[:, None, :] & valid[:, :, None]
        joint = (u + a[:, :, None] + c[:, None, :]).masked_fill(
            ~mask | (delta == 0), -1e4
        )
        end1 = (v + b[:, None, :]).masked_fill(~mask | (delta < 0), -1e4)
        end2 = (w + d[:, None, :]).masked_fill(~mask | (delta < 0), -1e4)
        return joint, end1, end2, y[:, :, 4:9]


def loss(net, x, tags, spans):
    j, h, t, z = net(x)
    a, b, c, d = spans.T
    r = torch.arange(len(x))
    return (
        F.cross_entropy(j.flatten(1), a * 36 + c)
        + F.cross_entropy(h[r, a], b)
        + F.cross_entropy(t[r, c], d)
        + 0.55 * F.cross_entropy(z.flatten(0, 1), tags.flatten())
    )


@torch.no_grad()
def check(net, x, y):
    out = []
    for v in x.split(256):
        j, h, t, _ = net.eval()(v)
        p = j.flatten(1).argmax(1)
        a, c = p // 36, p % 36
        r = torch.arange(len(v))
        out.append(torch.stack([a, h[r, a].argmax(1), c, t[r, c].argmax(1)], 1))
    return float((torch.cat(out) == y).all(1).float().mean())


if __name__ == "__main__":
    torch.manual_seed(718)
    x, t, y = data("learn")
    net = Pointers()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    print("parameters", sum(v.numel() for v in net.parameters()))
    best = -1
    start = time.time()
    for epoch, lr in enumerate(
        [
            0.003,
            0.003,
            0.0025,
            0.002,
            0.0018,
            0.0015,
            0.0012,
            0.001,
            0.00075,
            0.0005,
            0.0003,
            0.0002,
        ]
    ):
        opt.param_groups[0]["lr"] = lr
        total = 0
        net.train()
        for b in torch.randperm(len(x) - 2240).split(224):
            l = loss(net, x[b], t[b], y[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            total += l.item() * len(b)
        score = check(net, x[-2240:], y[-2240:])
        print(
            epoch + 1,
            round(total / (len(x) - 2240), 4),
            round(score, 5),
            round(time.time() - start, 2),
            flush=True,
        )
        if score > best:
            best = score
            Path("next/pointers.js").write_text(
                "globalThis.spanWeights="
                + json.dumps(
                    {k: pack(v) for k, v in net.state_dict().items()},
                    separators=(",", ":"),
                )
                + ";\n"
            )
