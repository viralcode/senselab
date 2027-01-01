"""Contrastive recurrent encoder and a shared recurrent step selector."""
import torch, base64, re, json
from torch import nn
from torch.nn import functional as F
from semantic_data import training_pairs
from build import ROOT

torch.manual_seed(3023)
torch.set_num_threads(3)
pairs, codes, allowed = training_pairs()


def words(q):
    return re.findall("[a-z]+|[0-9]+", q.lower())


vocab = ["<pad>", "<unk>"] + sorted({t for q, _ in pairs for t in words(q)})
# Suppress frequent context words by weighting inputs by document frequency.
df = torch.tensor([sum(t in words(q) for q, _ in pairs) for t in vocab])
gains = (1 + df / 5.0) ** (-0.5)
gains[1] = 0.25
lengths = torch.tensor([len(words(q)) for q, _ in pairs])
X = torch.zeros(len(pairs), int(lengths.max()), dtype=torch.long)
for i, (q, _) in enumerate(pairs):
    X[i, : lengths[i]] = torch.tensor([vocab.index(t) for t in words(q)])
Y = torch.tensor([y for _, y in pairs])


class Meaning(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab), 32, padding_idx=0)
        self.cell = nn.GRUCell(32, 48)
        self.prototypes = nn.Parameter(torch.randn(18, 48))

    def forward(self, x):
        h = torch.zeros(len(x), 48)
        z = torch.zeros_like(h)
        for i, t in enumerate((self.emb(x) * gains[x, None]).unbind(1)):
            h = self.cell(t, h)
            z = z + h * (lengths > i)[:, None]
        return F.normalize(z) @ F.normalize(self.prototypes).T * 14


model = Meaning()
opt = torch.optim.AdamW(model.parameters(), lr=0.015)
for epoch in range(160):
    x = X.clone()
    if epoch < 140:
        x[(torch.rand_like(x.float()) < 0.09) & (x > 1)] = 1
    pred = model(x)
    loss = F.cross_entropy(pred, Y, weight=torch.tensor([0.12] + [1.0] * 17))
    opt.zero_grad()
    loss.backward()
    opt.step()
print("encoder", len(pairs), int((pred.argmax(1) != Y).sum()), flush=True)

# One shared recurrent state per clause. The cell sees only local link
# identities and previous selections. It never receives the clause text.
links = ["then", "before", "after", "followed by", "preceded by"]
reverse = [False, False, True, False, True]


class Order(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(16, 12)
        self.score = nn.Linear(12, 1)

    def forward(self, x, h):
        h = self.cell(x.flatten(0, 1), h.flatten(0, 1)).view_as(h)
        return self.score(h).squeeze(-1), h


order = Order()
opt = torch.optim.AdamW(order.parameters(), lr=0.03)
for epoch in range(120):
    loss = 0
    for n in [2, 3, 4]:
        # Five direction patterns, one per connector. No 5 or 6 step chains.
        batch = len(links)
        x = torch.zeros(batch, n, 16)
        for k in range(batch):
            x[k, 1:, k] = 1
            x[k, :-1, 5 + k] = 1
        h = torch.zeros(batch, n, 12)
        done = torch.zeros(batch, n, dtype=torch.bool)
        for step in range(n - 1):
            a = x.clone()
            a[:, 1:, 10] = done[:, :-1]
            a[:, :-1, 11] = done[:, 1:]
            a[:, :, 12] = done
            logits, h = order(a, h)
            y = torch.tensor([n - 1 - step if r else step for r in reverse])
            loss = loss + F.cross_entropy(logits.masked_fill(done, -1e6), y)
            done = done.clone()
            done[torch.arange(batch), y] = True
    opt.zero_grad()
    loss.backward()
    opt.step()
print("selector loss", float(loss.detach()))


def pack(t):
    t = t.detach()
    scale = max(1e-9, float(t.abs().max()) / 127)
    return [
        scale,
        base64.b64encode((t / scale).round().to(torch.int8).numpy().tobytes()).decode(),
    ]


weights = {
    prefix + k: v
    for prefix, m in [("meaning.", model), ("order.", order)]
    for k, v in m.state_dict().items()
}
weights["meaning.emb.weight"] = weights["meaning.emb.weight"] * gains[:, None]
data = dict(
    vocab=vocab,
    links=links,
    rows=len(pairs),
    routes=[codes.index(c) + 1 for c in allowed],
    parameters=sum(t.numel() for t in weights.values()),
    weights={k: pack(t) for k, t in weights.items()},
)
print(data["parameters"])
(ROOT / "semantic.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
