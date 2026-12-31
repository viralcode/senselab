from corpus import *
import torch, json, time
from torch import nn
from torch.nn import functional as F

torch.manual_seed(20)
torch.set_num_threads(4)
rng = random.Random(20)
examples = []
for spec in programs():
    if spec not in EXCLUDE:
        for q in prompts(spec, 64, rng):
            examples.append((features(q), pieces(source(*spec))))
words = sorted(set(w for q, _ in examples for w in q))
tokens = ["<end>"] + sorted(set(w for _, s in examples for w in s))
ix = {k: i + 1 for i, k in enumerate(words)}
ti = {k: i for i, k in enumerate(tokens)}


def batch(rows):
    X = nn.utils.rnn.pad_sequence(
        [
            torch.tensor([ix[w] for w in q if w in ix], dtype=torch.long)
            for q, s in rows
        ],
        batch_first=True,
    )
    Y = nn.utils.rnn.pad_sequence(
        [torch.tensor([ti[w] for w in s] + [0]) for q, s in rows],
        batch_first=True,
        padding_value=-1,
    )
    return X, Y


X, Y = batch(examples)
span = 8


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(len(words) + 1, 96, padding_idx=0)
        nn.init.normal_(self.word.weight, std=0.07)
        self.word.weight.data[0].zero_()
        self.peer = nn.Linear(24, 24, bias=False)
        self.gate = nn.Parameter(torch.full((4, 4), -1.5))
        self.tok = nn.Embedding(len(tokens), 16)
        self.a = nn.Linear(96 + span * 16, 144)
        self.b = nn.Linear(144, len(tokens))

    def forward(self, q, y):
        v = self.word(q).sum(1).view(-1, 4, 24)
        z = v + torch.sigmoid(self.gate) @ torch.tanh(self.peer(v))
        h = torch.tanh(z.flatten(1))
        prev = F.pad(y.clamp(min=0), (span, 0)).unfold(1, span, 1)[:, :-1]
        x = self.tok(prev).flatten(2)
        emb = F.linear(h, self.a.weight[:, :96], self.a.bias)[:, None] + F.linear(
            x, self.a.weight[:, 96:]
        )
        return self.b(F.relu(emb))


model = Model()
opt = torch.optim.AdamW(model.parameters(), lr=0.006)
stats = []
start = time.time()
print(
    len(examples),
    len(words),
    len(tokens),
    Y.shape,
    sum(p.numel() for p in model.parameters()),
)


def export():
    vals = {
        k: v.detach().numpy().astype(float).round(5).tolist()
        for k, v in model.state_dict().items()
    }
    data = dict(tokens=tokens, words=words, span=span, params=vals)
    path = R / "writer.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)
    (R / "loss.json").write_text(json.dumps(stats, indent=2))


for epoch in range(20):
    if epoch in [10, 16]:
        for p in opt.param_groups:
            p["lr"] *= 0.45
    loss = errors = bad = n = 0
    for idx in torch.randperm(len(X)).split(192):
        q, y = X[idx], Y[idx]
        if epoch < 14:
            q = q.masked_fill(torch.rand(q.shape) < 0.035, 0)
        z = model(q, y)
        L = F.cross_entropy(z.flatten(0, 1), y.flatten(), ignore_index=-1)
        opt.zero_grad()
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        mask = y.ne(-1)
        wrong = z.detach().argmax(-1).ne(y) & mask
        errors += int(wrong.sum())
        bad += int(wrong.any(1).sum())
        loss += L.item() * int(mask.sum())
        n += int(mask.sum())
    stats.append(
        dict(
            epoch=epoch + 1,
            tokens=n,
            loss=round(loss / n, 6),
            wrong_tokens=errors,
            affected_rows=bad,
        )
    )
    print(round(time.time() - start, 2), stats[-1], flush=True)
    export()
