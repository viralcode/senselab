"""Predict a distribution of content in the next 128 tokens using local experience gates."""

import time
from transformer import W, torch, nn, F, np

C = 1537


def raw(name, dtype, width):
    return torch.from_numpy(
        np.fromfile(W / (name + ".raw"), dtype).reshape(-1, width)
    ).to(torch.float32 if dtype == "f" else torch.long)


def get(label):
    return [
        raw(label + k, t, n)
        for k, t, n in zip("QRXZY", ["H", "I", "f", "f", "H"], [4, 8, 32, 32, 8])
    ]


def dist(y):
    a = torch.zeros(len(y), C)
    a.scatter_add_(1, y, torch.ones_like(y, dtype=torch.float32))
    a[:, 0] = 0
    return F.normalize(a, 1, dim=1)


class Planner(nn.Module):
    def __init__(self, prior, mix):
        super().__init__()
        self.mix = mix
        self.register_buffer("prior", prior)
        self.register_buffer("futures", raw("futures", "H", 6), persistent=False)
        self.local = nn.Embedding(100000, 24, sparse=True)
        nn.init.zeros_(self.local.weight)
        self.shared = nn.Parameter(torch.randn(24) * 0.25)
        self.semantic = nn.Linear(32, C, bias=False)
        self.copy = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(-1.5))

    def scores(self, r, x):
        p = self.shared + self.local(r)
        h = torch.tanh(
            (p[:, :, :16].reshape(-1, 8, 4, 4) * x.view(-1, 8, 1, 4)).sum(-1)
            + p[:, :, 16:20]
        )
        h = (1 - self.mix) * h + self.mix * h.mean(1, keepdim=True)
        return (p[:, :, 20:] * h).sum(-1) + self.bias

    def forward(self, q, r, x, z):
        s = F.softplus(self.scores(r, x))
        a = self.semantic(z) + self.prior
        a = a.scatter_add(1, q, self.copy.expand_as(q))
        a = a.scatter_add(1, self.futures[r].flatten(1), s.repeat_interleave(6, dim=1))
        a[:, 0] = -100
        return a


def run():
    train = [torch.cat(v) for v in zip(get("short"), get("full"))]
    valid = [x[:256] for x in get("test")]
    train_y = train.pop()
    dev_y = dist(valid.pop())
    count = torch.bincount(train_y.ravel(), minlength=C).float() + 3
    count[0] = 0
    prior = torch.log(count / count.sum() + 1e-12)
    print(
        "distinct routed training networks",
        train[1].unique().numel(),
        "usable prefixes",
        int((train_y[:, 0] > 0).sum()),
    )
    for label, mix in [("linked", 0.35), ("isolated", 0.0)]:
        torch.manual_seed(215)
        model = Planner(prior, mix)
        opt = torch.optim.AdamW(
            [w for n, w in model.named_parameters() if not n.startswith("local")],
            lr=0.025,
        )
        local = torch.optim.SGD(model.local.parameters(), lr=0.035)
        start = time.time()
        for epoch in range(4):
            loss = 0
            for batch in torch.randperm(len(train_y)).split(1024):
                opt.zero_grad(set_to_none=True)
                local.zero_grad(set_to_none=True)
                logits = model(*(x[batch] for x in train))
                batch_loss = F.cross_entropy(
                    logits, dist(train_y[batch]), reduction="sum"
                )
                batch_loss.backward()
                loss += batch_loss.item()
                local.step()
                for p in opt.param_groups[0]["params"]:
                    p.grad.div_(len(batch))
                opt.step()
            with torch.no_grad():
                d = F.cross_entropy(model(*valid), dev_y, reduction="sum") / dev_y.sum()
                print(
                    label,
                    epoch + 1,
                    round(loss / (train_y[:, 0] > 0).sum().item(), 5),
                    "dev nll",
                    round(d.item(), 5),
                    "seconds",
                    round(time.time() - start, 1),
                )
        np.savez(
            W / (label + ".npz"),
            **{k: t.detach().numpy() for k, t in model.state_dict().items()},
        )


def load(label):
    w = np.load(W / (label + ".npz"))
    model = Planner(torch.tensor(w["prior"]), 0.35 if label == "linked" else 0.0)
    model.load_state_dict({k: torch.tensor(v) for k, v in w.items()})
    return model


def gradients():
    model = load("linked")
    q, r, x, z, y = get("test")
    i = 256
    for mix in [0.35, 0.0]:
        model.zero_grad()
        model.mix = mix
        s = model.scores(r[i : i + 1], x[i : i + 1])
        s[0, 0].backward()
        grad = model.local.weight.grad.coalesce()
        values = grad.values().norm(dim=1)
        rows = grad.indices()[0]
        own = values[rows == r[i, 0]].item()
        peer = values[rows != r[i, 0]].sum().item()
        print("mix", mix, "owner norm", own, "sum peer norms", peer)
        assert (
            own > 0
            and (peer > 0) == (mix > 0)
            and set(rows.tolist()) <= set(r[i].tolist())
        )


if __name__ == "__main__":
    run()
    gradients()
