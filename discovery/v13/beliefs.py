"""Trainable per-report evidence networks and signed message passing."""

import random
from language import HERE, torch, F, json
from torch import nn
from safetensors.torch import load_file, save_file


def inputs(trust):
    return torch.stack([trust, trust.square(), torch.ones_like(trust)], -1)


def local(theta, trust):
    # Each observation gets 16 scalars: three inputs, four units, four outputs to sum.
    w = theta[..., :12].unflatten(-1, (3, 4))
    hidden = torch.tanh((inputs(trust).unsqueeze(-1) * w).sum(-2))
    return (hidden * theta[..., 12:]).sum(-1)


def graph(values):
    valid = values >= 0
    edge = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    return ((values.unsqueeze(-1) == values.unsqueeze(-2)).float() * 2 - 1) * edge


class Vote(nn.Module):
    def __init__(self):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(16) * 0.35)
        self.read = nn.Sequential(nn.Linear(4, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, theta, trust, edges, link=True):
        z = local(theta, trust)
        if not link:
            return z
        peer = edges - torch.diag_embed(edges.diagonal(dim1=-2, dim2=-1))
        strengths = F.softplus(z)
        support = (peer.clamp(min=0) @ strengths.unsqueeze(-1)).squeeze(-1)
        oppose = ((-peer).clamp(min=0) @ strengths.unsqueeze(-1)).squeeze(-1)
        return self.read(torch.stack([z, support, oppose, trust], -1)).squeeze(-1)

    @classmethod
    def load(cls):
        net = cls()
        net.load_state_dict(load_file(HERE / "beliefs.safetensors"))
        return net.eval().requires_grad_(False)

    def tune(self, trust, values, prior=None, steps=6):
        """Regularized self-distillation of source priors. Updates both ends of each edge."""
        edges = graph(values)
        seed = self.seed.detach().expand(*trust.shape, 16)
        if prior is None:
            prior = seed
        theta = prior.clone().requires_grad_()
        valid = values >= 0
        for _ in range(steps):
            z = self(theta, trust, edges)
            own = local(theta, trust)
            anchor = F.binary_cross_entropy_with_logits(own, trust, reduction="none")
            # Trust is supplied, never replaced by hidden evaluation labels.
            soft = F.binary_cross_entropy_with_logits(z, trust, reduction="none")
            loss = ((anchor + 0.06 * soft) * valid).sum() + 0.3 * (
                theta - seed
            ).square().sum()
            grad = torch.autograd.grad(loss, theta)[0]
            with torch.no_grad():
                theta -= 0.065 * grad
        return theta.detach()


def samples(n, seed):
    # Independent simulated sources, occasional shared bias without a recognizable source ID.
    rng = random.Random(seed)
    v = torch.full((n, 8), -1, dtype=torch.long)
    p = torch.full((n, 8), 0.5)
    for i in range(n):
        count = rng.randint(1, 8)
        kinds = rng.choice([2, 2, 3, 4])
        systematic = rng.random() < 0.07
        a = []
        b = []
        for j in range(count):
            r = rng.uniform(0.51, 0.995)
            a.append(
                0 if rng.random() < r and not systematic else rng.randrange(1, kinds)
            )
            b.append(r)
        v[i, :count] = torch.tensor(a)
        p[i, :count] = torch.tensor(b)
    return p, v


def train():
    torch.manual_seed(538)
    p, v = samples(18000, 174)
    net = Vote()
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    for epoch in range(20):
        for b in torch.randperm(len(p)).split(256):
            prob = p[b]
            y = v[b]
            mask = y >= 0
            theta = net.seed.expand(*prob.shape, 16)
            score = net(theta, prob, graph(y))
            own = local(theta, prob)
            loss = F.binary_cross_entropy_with_logits(
                score[mask], (y[mask] == 0).float()
            ) + 0.35 * F.binary_cross_entropy_with_logits(own[mask], prob[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch + 1, round(loss.item(), 5), flush=True)
    save_file(net.state_dict(), HERE / "beliefs.safetensors")
    net = Vote.load()
    p, v = samples(2000, 762)
    th = net.tune(p, v)
    report = {}
    for name, logits in [
        ("isolated", net(th, p, graph(v), False)),
        ("shared", net(net.seed.expand_as(th), p, graph(v))),
        ("updated", net(th, p, graph(v))),
    ]:
        logits[v < 0] = -100
        ix = logits.argmax(-1)
        chosen = v[torch.arange(len(v)), ix]
        report[name] = dict(
            correct=int((chosen == 0).sum()),
            n=len(v),
            brier=float(
                ((logits[v >= 0].sigmoid() - (v[v >= 0] == 0).float()) ** 2).mean()
            ),
        )
    probe = th[:1, :3].clone().requires_grad_()
    test = net(probe, torch.tensor([[0.8, 0.7, 0.6]]), graph(torch.tensor([[0, 0, 1]])))
    grad = torch.autograd.grad(test[0, 0], probe)[0].norm(dim=-1).flatten()
    assert (grad > 0).all()
    report["gradient_norms"] = grad.tolist()
    print(report)
    (HERE / "beliefs.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    train()
