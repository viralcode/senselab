"""Fit contextual word features, source-span tags and a neural token readout.
The original int8 checkpoint is immutable. No validation prompts are used here.
"""
import base64, json, re
import torch
from torch import nn
from torch.nn import functional as F
from build import ROOT, load
from instruction_data import corpus

torch.set_num_threads(3)
torch.manual_seed(3012)
meta = load(include_instruction=False)


def frozen(name, cols=None):
    raw = bytearray(base64.b64decode(meta["arrays"][name]))
    if name in meta["scales"]:
        a = torch.frombuffer(raw, dtype=torch.int8).float() * meta["scales"][name]
    else:
        a = torch.frombuffer(raw, dtype=torch.float32)
    return a if not cols else a.reshape(-1, cols)


rows = corpus()
codes = list(dict.fromkeys(c for _, c, _ in rows if c))
N = len(codes) + 1
lex = re.compile(
    r""" "(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|“[^”]*”|‘[^’]*’|[^\W_]+|[^\s] """, re.X
)


def word(t):
    if t[0] in "\"'“‘" and len(t) > 1:
        return "<quoted>"
    return "<number>" if t.isascii() and t.isdecimal() else t.lower()


words = ["<pad>", "<unk>"] + sorted(
    {
        word(t)
        for q, _, msg in rows
        for t in lex.findall(q)
        if not msg or t not in lex.findall(msg) or word(t) == "<quoted>"
    }
)
B = len(rows)
L = max(len(lex.findall(q)) for q, _, _ in rows)
X = torch.zeros(B, L, dtype=torch.long)
Y = torch.zeros(B, dtype=torch.long)
tags = torch.zeros(B, L)
for i, (q, c, msg) in enumerate(rows):
    Y[i] = codes.index(c) + 1 if c else 0
    for j, m in enumerate(lex.finditer(q)):
        w = word(m[0])
        X[i, j] = words.index(w) if w in words else 1
        if msg and q.rindex(msg) <= m.start() < q.rindex(msg) + len(msg):
            tags[i, j] = 1

# Teacher-forced v29 causal features with a new copy action.
tok = frozen("tokens.weight", 20)
pos = frozen("positions.weight", 32)
ctx = frozen("context.weight", 232)
out = frozen("predict.weight", 256)
bias = frozen("predict.bias")
V = len(tok)
inputs = []
labels = []
owners = []
for owner, c in enumerate(codes):
    pieces = re.findall(r"\n *| ?[a-zA-Z_]\w*| ?\d+| ?(?:==|!=|\*\*|//|>=|<=)| ?.", c)
    assert "".join(pieces) == c
    ids = [0] * 9
    total = torch.zeros(20)
    for t, p in enumerate(pieces + ["<eos>"]):
        total = total + tok[ids[-1]]
        inputs.append(
            torch.cat([tok[ids[-9:]].flatten(), pos[t], total / (t + 1) ** 0.5])
        )
        label = V + 1 if p == "#" else V if p == "@" else meta["tokens"].index(p)
        labels.append(label)
        owners.append(owner)
        ids.append(0 if label >= V else label)
context = torch.stack(inputs) @ ctx.T
labels = torch.tensor(labels)
owners = torch.tensor(owners)


class Extension(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(words), 24, padding_idx=0)
        self.window = nn.Linear(72, 48)
        self.tag = nn.Linear(48, 1)
        self.route = nn.Linear(96, N)
        self.goal = nn.Parameter(torch.randn(N - 1, 256) * 0.1)
        self.repair = nn.Linear(256, V + 2, bias=False)
        nn.init.zeros_(self.repair.weight)

    def forward(self, x):
        mask = x != 0
        emb = F.pad(self.emb(x), (0, 0, 1, 1))
        window = torch.cat([emb[:, i : i + L] for i in range(3)], -1)
        h = F.relu(self.window(window)) * mask.unsqueeze(-1)
        pool = torch.cat((h.amax(1), h.sum(1) / mask.sum(1, keepdim=True)), 1)
        return self.route(pool), self.tag(h).squeeze(-1)

    def token_loss(self):
        h = F.relu(context + self.goal[owners])
        logits = F.pad(F.linear(h, out, bias), (0, 2)) + self.repair(h)
        return F.cross_entropy(logits, labels), int((logits.argmax(1) != labels).sum())


copy_mask = (X > 0) & (tags.sum(1, keepdim=True) > 0)
net = Extension()
optimizer = torch.optim.AdamW(
    [
        {"params": list(net.parameters())[1:], "lr": 0.014},
        {"params": [net.goal], "lr": 0.12},
    ],
    weight_decay=0.005,
)
for epoch in range(221):
    x = X.clone()
    if epoch < 175:
        x[(torch.rand_like(tags) < 0.045) & (x > 2)] = 1
    route, tag = net(x)
    token, wrong = net.token_loss()
    loss = (
        F.cross_entropy(route, Y)
        + F.binary_cross_entropy_with_logits(
            tag[copy_mask], tags[copy_mask], pos_weight=torch.tensor(3.0)
        )
        + token
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 40 == 0:
        print(
            epoch,
            float(loss.detach()),
            int((route.argmax(1) != Y).sum()),
            int(((tag > 0) != tags.bool())[copy_mask].sum()),
            wrong,
            flush=True,
        )


def export(v):
    v = v.detach()
    scale = max(float(v.abs().max()) / 127, 1e-9)
    return [
        scale,
        base64.b64encode((v / scale).round().to(torch.int8).numpy().tobytes()).decode(),
    ]


data = dict(
    words=words,
    classes=N,
    rows=B,
    parameters=sum(p.numel() for p in net.parameters()),
    weights={k: export(v) for k, v in net.state_dict().items()},
)
print(data["parameters"], len(words), N)
(ROOT / "instruction.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
