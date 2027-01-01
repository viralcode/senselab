"""Train the SenseLab dialogue head on short turns and the frozen writer features."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
# The same frozen prompt embedding runs in the browser.
SOURCE = (ROOT / "bytes.json").read_bytes()
SEED = 3081
torch.set_num_threads(4)
torch.manual_seed(SEED)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=ROOT / "dialogue.json")
args = parser.parse_args()

turns = {
    "?example": "example;for example;show me an example;real life example;give me an example;use an analogy;like what;can you illustrate;give examples;give me a concrete example;such as;make it concrete;show me how;what would that look like",
    "?more": "more;why;why is that;why is that so;how so;how does it work;how does that work;how come;what happens next;what else;explain that;tell me more;tell me more about it;can you elaborate;elaborate;go deeper;in depth;more detail;explain in detail;go on;continue;expand on that;expand;another;another one;next;one more;more please;and then;then what;explain further;why does that happen;what do you mean;what about it;how",
    "?simple": "simpler;make it simple;explain simply;in plain english;in simple terms;like i'm five;eli5;i don't understand;make it easier;simplify;simplify it;explain like i am five;break it down;make it shorter;shorter;in brief;say it differently;can you explain it again;repeat that;what was that",
    "?context": "what were we talking about;what were we discussing;what did i ask;previous question;last question;what did i just say;what was my question;what was my last question;recap;recap our chat;summarize our conversation;what did we talk about;what do you remember about me",
}
labels, samples, targets = [], [], []
for line in (ROOT / "dialogue.txt").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    name, examples, *answers = line.split("|")
    assert len(answers) == 3 and name not in labels
    labels.append(name)
    for question in examples.split(";"):
        if question:
            samples.append((question, name))
    for style, answer in enumerate(answers):
        targets.append((len(labels) - 1, style, answer.split()))
for name, phrases in turns.items():
    samples.extend((q, name) for q in phrases.split(";"))
for topic in labels:
    if topic[0] not in "@+":
        samples.extend(
            (q + topic, topic)
            for q in ["tell me about ", "explain ", "what is ", "teach me about "]
        )
samples.extend(
    (q, "@unknown")
    for q in [
        "tell me about",
        "who is",
        "what is the",
        "where is",
        "do you know about",
        "what is a",
        "who was",
        "what is known about",
        "how many",
        "what can you tell me about",
        "what do you think of",
        "could you explain",
        "who won",
        "how to make",
        "what is the name of",
        "do you know who",
        "tell me about the",
        "can we talk about",
        "when did",
        "how old is",
        "what are the",
        "what do you know about",
        "how can i make",
    ]
)
samples = list(dict.fromkeys(samples))
routes = sorted({label for _, label in samples})
common = "a an are is be do can could would should would the i you to for me about what please how tell explain give show my your in of on and some more why does it this that with understand".split()


def features(q):
    words = re.findall(r"[a-z]+|[0-9]+", q.lower())
    return set(
        words
        + [a + " " + b for a, b in zip(words, words[1:])]
        + ["~" + w[i : i + 3] for w in words if len(w) >= 4 for i in range(len(w) - 2)]
    )


def pack(t):
    t = t.detach()
    scale = max(float(t.abs().max()) / 127, 1e-9)
    return [
        scale,
        base64.b64encode((t / scale).round().to(torch.int8).numpy().tobytes()).decode(),
    ]


# Use the deployed JS encoder, so changes in tokenization also reach training.
base = json.loads(
    subprocess.check_output(
        [
            "node",
            "-e",
            """
const m = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const writer = require('./writer.js')({arrays:{},words:[],tokens:[],bytes:m.bytes});
console.log(JSON.stringify(m.q.map(q=>Array.from(writer.embed(q).key))));
""",
        ],
        input=json.dumps(dict(bytes=json.loads(SOURCE), q=[q for q, _ in samples])),
        cwd=ROOT,
        text=True,
    )
)
vocab = sorted(set().union(*(features(q) for q, _ in samples)))
index = {k: i for i, k in enumerate(vocab)}
x = torch.zeros(len(samples), len(vocab))
for i, (q, _) in enumerate(samples):
    for f in features(q):
        x[i, index[f]] = 1
gain = (1 + x.sum(0) / 4) ** -0.45 * torch.tensor(
    [
        0.17 if t.startswith("~") else 0.16 if t in common else 0.75 if " " in t else 1
        for t in vocab
    ]
)
x = torch.cat((x * gain, 0.20 * torch.tensor(base)), 1)
y = torch.tensor([routes.index(label) for _, label in samples])
vectors = nn.Parameter(torch.randn(x.size(1), 48) * 0.05)
keys = nn.Parameter(torch.randn(len(routes), 48))
opt = torch.optim.AdamW([vectors, keys], lr=0.025)
for epoch in range(150):
    z = F.normalize(F.dropout(x, p=0.12, training=epoch < 120) @ vectors)
    logits = 16 * z @ F.normalize(keys).T
    loss = F.cross_entropy(logits, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(
    "Intent",
    len(samples),
    len(routes),
    "errors",
    int((logits.argmax(1) != y).sum()),
    flush=True,
)
# Co-occurring feature rows can share one vector without altering training sums.
slots, groups = [], {}
for j, t in enumerate(vocab):
    slots.append(
        groups.setdefault(
            (tuple(x[:, j].nonzero().flatten().tolist()), float(gain[j])), len(groups)
        )
    )
shared = torch.zeros(len(groups), 48)
shared.index_add_(0, torch.tensor(slots), vectors.detach()[:-48] * gain[:, None])
shared /= torch.bincount(torch.tensor(slots))[:, None]

# A single autoregressive recurrent decoder. No answer strings are exported.
tokens = ["<end>"] + sorted({s for _, _, words in targets for s in words})
lookup = {v: i for i, v in enumerate(tokens)}
N = len(targets)
inputs = torch.zeros(
    N, max(len(words) for _, _, words in targets) + 1, dtype=torch.long
)
expected = torch.full_like(inputs, -100)
for i, (_, _, words) in enumerate(targets):
    ids = torch.tensor([lookup[word] for word in words])
    inputs[i, 1 : len(words) + 1] = ids
    expected[i, : len(words)] = ids
    expected[i, len(words)] = 0
topic = torch.tensor([i for i, _, _ in targets])
style = torch.tensor([j for _, j, _ in targets])
mask = expected != -100


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.topic = nn.Embedding(len(labels), 64)
        self.style = nn.Embedding(3, 24)
        self.word = nn.Embedding(len(tokens), 40)
        self.cell = nn.GRU(128, 128, batch_first=True)
        self.emit = nn.Linear(128, len(tokens))

    def forward(self):
        ctx = torch.cat((self.topic(topic), self.style(style)), 1)
        text = self.word(inputs)
        data = torch.cat((text, ctx[:, None, :].expand(-1, text.size(1), -1)), 2)
        states, _ = self.cell(data)
        return self.emit(states[mask])


model = Decoder()
opt = torch.optim.AdamW(model.parameters(), lr=0.012)
truth = expected[mask]
print(
    "Training",
    N,
    "sequences",
    len(tokens),
    "vocabulary",
    len(truth),
    "steps",
    flush=True,
)
for epoch in range(400):
    pred = model()
    loss = F.cross_entropy(pred, truth)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    if epoch % 20 == 0:
        err = int((pred.argmax(1) != truth).sum())
        print("Epoch", epoch, "loss", round(loss.item(), 5), "errors", err, flush=True)
        if err == 0 and loss.item() < 0.005:
            break
params = dict(
    vectors=shared, projection=vectors.detach()[-48:] * 0.20, keys=F.normalize(keys)
)
for name, value in model.state_dict().items():
    name = re.sub(r"cell\.(weight|bias)_(ih|hh)_l0", r"cell.\2.\1", name)
    params[name] = value
checkpoint = dict(
    parent=hashlib.sha256(SOURCE).hexdigest(),
    labels=labels,
    routes=routes,
    vocab=vocab,
    slots=slots,
    common=common,
    tokens=tokens,
    rows=len(samples),
    sequences=N,
    steps=len(truth),
    parameters=sum(t.numel() for t in params.values()),
    weights={k: pack(v) for k, v in params.items()},
)
print("Parameters", checkpoint["parameters"])
args.out.write_text(json.dumps(checkpoint, separators=(",", ":")) + "\n")
