"""Represent a relationship without a fixed category inventory. No relation IDs in fit."""

from language import HERE, W, F, torch, np, json
from torch import nn
from safetensors.torch import save_file, load_file
import collections


class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(384))
        self.body = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128)
        )

    def forward(self, x):
        return F.normalize(
            self.body(F.dropout(x - self.center, 0.13, self.training)), dim=-1
        )

    @classmethod
    def read(cls):
        net = cls()
        net.load_state_dict(load_file(HERE / "projection.safetensors"))
        return net.eval()


def train():
    torch.manual_seed(201)
    x = torch.from_numpy(np.load(W / "learn.mini.npy"))
    ids = torch.tensor(json.loads((W / "target.json").read_text()))
    index = collections.defaultdict(list)
    for i, label in enumerate(ids.tolist()):
        index[label].append(i)
    model = Project()
    model.center.copy_(x.mean(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, fused=True)
    rng = np.random.default_rng(131)
    for epoch in range(10):
        alt = np.arange(len(x))
        for group in index.values():
            if len(group) > 1:
                p = rng.permutation(group)
                alt[p] = np.roll(p, 1)
        alt = torch.tensor(alt)
        total = 0.0
        for b in torch.randperm(len(x)).split(448):
            c = alt[b]
            z, y = model(x[b]), model(x[c])
            same = ids[b, None] == ids[b][None, :]
            # Backpropagate through both endpoints of the contrastive pair.
            sim = z @ y.T / 0.075
            sim = sim.masked_fill(same.fill_diagonal_(False), -1e4)
            target = torch.arange(len(b))
            loss = (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) * 0.5
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(epoch + 1, total / len(x), flush=True)
    save_file(model.state_dict(), HERE / "projection.safetensors")


def relation_scores(q, support, network, adapt=True):
    """B episodes, L local groups, K experiences. No query labels enter adaptation."""
    with torch.no_grad():
        q = network(q)
        z = network(support)

    def score(v):
        return (F.normalize(v.mean(2), dim=-1) * q[:, None]).sum(-1)

    if not adapt or z.shape[2] < 2:
        return score(z)
    # Per-experience diagonal network. Contrast a member with all other members
    # in this episode, using support membership as the correction signal.
    n, l, k, d = z.shape
    w = torch.ones_like(z, requires_grad=True)
    b = torch.zeros_like(z, requires_grad=True)
    i = torch.arange(l * k)
    positive = (i[:, None] // k == i[None, :] // k).fill_diagonal_(False)
    for _ in range(4):
        v = F.normalize(torch.tanh(w * z + b), dim=-1).flatten(1, 2)
        logits = (v @ v.transpose(1, 2) / 0.15).masked_fill(
            torch.eye(l * k, dtype=torch.bool), -1e4
        )
        loss = (
            -(logits.log_softmax(-1) * positive).sum() / (k - 1)
            + 0.5 * ((w - 1).square() + b.square()).sum()
        )
        dw, db = torch.autograd.grad(loss, [w, b])
        with torch.no_grad():
            w -= 0.012 * dw
            b -= 0.012 * db
    return score(torch.tanh(w.detach() * z + b.detach()))


def evaluate():
    net = Project.read()
    x = torch.from_numpy(np.load(W / "blind.mini.npy"))
    labels = np.array(json.loads((W / "score-only.json").read_text()))
    pools = np.stack([np.flatnonzero(labels == l) for l in np.unique(labels)])
    rng = np.random.default_rng(501)
    # Replay the exact evaluation episodes of Lab 12, including its bootstrap RNG draws.
    for _ in range(2000):
        rng.choice(np.zeros(len(x), int), len(x))
    episodes = np.stack(
        [
            [
                rng.choice(pools[c], 6, replace=False)
                for c in rng.choice(len(pools), 5, replace=False)
            ]
            for _ in range(2000)
        ]
    )
    results = {}
    for k in [1, 5]:
        counts = collections.Counter()
        for e in np.array_split(episodes, 32):
            q = x[e[:, 0, 0]]
            support = x[e[:, :, 1 : k + 1]]
            sim = (support * q[:, None, None]).sum(-1)
            mean = (F.normalize(support.mean(2), dim=-1) * q[:, None]).sum(-1)
            base = relation_scores(q, support, net, False)
            tuned = relation_scores(q, support, net, True)
            for name, v in [
                ("nearest", sim.amax(-1)),
                ("centroid", mean),
                ("projection", base),
                ("projection_and_local", tuned),
            ]:
                best = v == v.amax(1, keepdim=True)
                counts[name] += float((best[:, 0] / best.sum(1)).sum())
        results[k] = {name: n / len(episodes) for name, n in counts.items()}
    print(results)
    (HERE / "relations.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--evaluate" not in sys.argv:
        train()
    evaluate()
