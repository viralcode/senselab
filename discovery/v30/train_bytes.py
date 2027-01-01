"""Learn metric representations and a prompt-conditioned UTF-8 decoder on CPU."""
import argparse, base64, json, re, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from semantic_data import training_pairs
from byte_data import TASKS, source

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--descriptions", type=int, choices=[1, 2, 3, 4], default=4)
parser.add_argument("--seed", type=int, default=3067)
parser.add_argument("--out", type=Path)
parser.add_argument("--variant", choices=["shared", "wide", "narrow"], default="shared")
args = parser.parse_args()
if (
    args.descriptions != 4 or args.seed != 3067 or args.variant != "shared"
) and args.out is None:
    parser.error("Specify --out for experiments to keep the shipped weights intact.")
dim, width = {"shared": (48, 80), "wide": (48, 160), "narrow": (24, 96)}[args.variant]
torch.manual_seed(args.seed)
torch.set_num_threads(4)
root = Path(__file__).resolve().parent
pairs, _, allowed = training_pairs()
labels = ["other"] + ["list" + str(i) for i in range(len(allowed))] + list(TASKS)
items = [
    (q, labels.index(name))
    for name, (phrases, *_) in TASKS.items()
    for q in phrases.split("|")[: args.descriptions]
]
# Exclude overlaps with the entire new set at every budget.
new = {q for phrases, *_ in TASKS.values() for q in phrases.split("|")}
pairs = [(q, k) for q, k in pairs if q not in new] + items
skip = set(
    "a an the and to of it i please would can could write return create function me python program for that given in from each all every is are as which using on generate calculate determine this these do my make you get find them code".split()
)


def features(q):
    words = [w for w in re.findall(r"[a-z]+|\d+", q.lower()) if w not in skip]
    return (
        words
        + ["~" + w[i : i + 3] for w in words if len(w) >= 4 for i in range(len(w) - 2)]
        + [a + " " + b for a, b in zip(words, words[1:])]
    )


vocab = sorted({t for q, _ in pairs for t in features(q)})
index = {t: i for i, t in enumerate(vocab)}
x = torch.zeros(len(pairs), len(vocab))
for i, (q, _) in enumerate(pairs):
    for t in features(q):
        x[i, index[t]] = 1
y = torch.tensor([y for _, y in pairs])
gain = (1 + x.sum(0) / 5) ** -0.42 * torch.tensor(
    [0.28 if t.startswith("~") else 0.65 if " " in t else 1 for t in vocab]
)
# Unit-scale keys, cosine loss against a learned centroid for each group.
vectors = nn.Parameter(torch.randn(len(vocab), dim) * 0.08)
keys = nn.Parameter(torch.randn(len(labels), dim))
opt = torch.optim.AdamW([vectors, keys], lr=0.025)
wt = torch.tensor([0.08] + [1.0] * len(allowed) + [4.0] * len(TASKS))
for e in range(200):
    a = x * gain
    z = F.normalize(F.dropout(a, p=0.18, training=e < 175) @ vectors)
    logits = 16 * z @ F.normalize(keys).T
    loss = F.cross_entropy(logits, y, weight=wt)
    opt.zero_grad()
    loss.backward()
    opt.step()
print("metric", len(pairs), len(vocab), int((logits.argmax(1) != y).sum()), flush=True)
# The decoder never receives source text at inference. A 12-byte window,
# a positional signal and a continuous key predict the next byte or EOS.
targets = allowed + [source(name) for name in TASKS]
for t in targets:
    compile(t, "training", "exec")
ctx = []
pos = []
owners = []
next_byte = []
for key, t in enumerate(targets, 1):
    prefix = [256] * 12
    for j, b in enumerate([*t.encode(), 256]):
        ctx.append(prefix[-12:])
        prefix.append(b)
        pos.append(
            [math.sin(j / (1.45**i)) for i in range(12)]
            + [math.cos(j / (1.45**i)) for i in range(12)]
        )
        owners.append(key)
        next_byte.append(b)
ctx = torch.tensor(ctx)
pos = torch.tensor(pos)
owners = torch.tensor(owners)
truth = torch.tensor(next_byte)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(257, 12)
        self.read = nn.Linear(168 + dim, width)
        self.mix = nn.Linear(width, width)
        self.emit = nn.Linear(width, 257)

    def forward(self, key):
        h = F.relu(self.read(torch.cat([self.embed(ctx).flatten(1), pos, 6 * key], 1)))
        return self.emit(F.relu(self.mix(h)))


net = Decoder()
opt = torch.optim.AdamW(net.parameters(), lr=0.008)
centers = F.normalize(keys).detach()
for e in range(360):
    noise = 0.045 if e < 280 else 0.015
    pred = net(centers[owners] + torch.randn(len(owners), dim) * noise)
    loss = F.cross_entropy(pred, truth)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if e % 60 == 0:
        print(
            "byte",
            e,
            len(owners),
            float(loss.detach()),
            int((pred.argmax(1) != truth).sum()),
            flush=True,
        )


def pack(t):
    t = t.detach()
    scale = max(float(t.abs().max()) / 127, 1e-9)
    return [
        scale,
        base64.b64encode((t / scale).round().to(torch.int8).numpy().tobytes()).decode(),
    ]


# Tie features that always occurred in precisely the same training rows.
# Taking the mean preserves their summed contribution on those rows.
groups = {}
slots = []
for col in x.T:
    active = tuple(col.nonzero().flatten().tolist())
    slots.append(groups.setdefault(active, len(groups)))
if args.variant != "shared":
    slots = list(range(len(vocab)))
slot_ids = torch.tensor(slots)
shared = torch.zeros(max(slots) + 1, dim)
shared.index_add_(0, slot_ids, vectors.detach() * gain[:, None])
shared /= torch.bincount(slot_ids)[:, None]
params = dict(vectors=shared, keys=centers, **net.state_dict())
data = dict(
    vocab=vocab,
    slots=slots,
    skip=sorted(skip),
    rows=len(pairs),
    byteTargets=len(targets),
    firstNew=1 + len(allowed),
    parameters=sum(t.numel() for t in params.values()),
    weights={name: pack(t) for name, t in params.items()},
)
print(data["parameters"])
(args.out or root / "bytes.json").write_text(
    json.dumps(data, separators=(",", ":")) + "\n"
)
