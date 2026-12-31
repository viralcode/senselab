"""Train printed-word and speech encoders with corpus-derived text anchors."""

import corpus
from pathlib import Path
import json, gzip, re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sensors import WORDS, OUT
from text import OUT as TEXT, CORPUS, norm

torch.manual_seed(316)
torch.set_num_threads(3)


def tower():
    return nn.Sequential(
        nn.Linear(1024, 192), nn.ReLU(), nn.Dropout(0.22), nn.Linear(192, 64)
    )


class Aligned(nn.Module):
    def __init__(self, start):
        super().__init__()
        self.image = tower()
        self.sound = tower()
        self.text = nn.Parameter(start.clone())

    def forward(self, x, s):
        return norm(self.image(x)), norm(self.sound(s)), norm(self.text)


def data(name):
    f = np.load(OUT / (name + ".npz"))
    return [torch.from_numpy(f[k]) for k in ("image", "sound", "y")]


def anchors():
    f = np.load(TEXT / "refined.npz")
    vocab = json.loads((TEXT / "vocab.json").read_text())["vocab"]
    word = torch.FloatTensor(f["words"][[vocab.index(w) for w in WORDS]])
    memory = torch.FloatTensor(f["memory"])
    ids = {w: [] for w in WORDS}
    for i, r in enumerate(corpus.rows()):
        for w in set(re.findall("[a-z]+", " ".join(r[4:]).lower())).intersection(ids):
            ids[w].append(i)
    count = {w: len(v) for w, v in ids.items()}
    print("matched memories", count, flush=True)
    means = norm(torch.stack([memory[v].mean(0) for v in ids.values()]))
    return norm(0.7 * word + 0.3 * means), count


def train():
    init, count = anchors()
    model = Aligned(init)
    x, s, y = data("train")
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(32):
        model.train()
        for ix in torch.randperm(len(y)).split(128):
            i, a, t = model(x[ix], s[ix])
            score = lambda z: F.cross_entropy((z @ t.T) * 16, y[ix])
            # Simultaneous gradients into both sensory networks and the shared text anchors.
            loss = (
                score(i)
                + score(a)
                + 0.4 * score(norm(i + a))
                + 0.3 * (1 - (i * a).sum(1)).mean()
                + 2 * (1 - (t * init).sum(1)).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 8 == 7:
            print("epoch", epoch + 1, loss.item(), flush=True)
    torch.save(model.state_dict(), OUT / "joint.pt")
    return model, count


def quantized(model):
    layers = {}
    with torch.no_grad():
        for n, v in model.named_parameters():
            scale = float(v.abs().max() / 127)
            q = torch.round(v / scale).to(torch.int8)
            layers[n] = dict(scale=scale, shape=list(v.shape), data=q.numpy().tobytes())
            v.copy_(q.float() * scale)
    return layers


@torch.no_grad()
def evaluate(model, count):
    model.eval()
    x, s, y = data("test")
    i, a, t = model(x, s)
    acc = lambda b: round((b.argmax(1) == y).float().mean().item(), 6)
    scores = {}
    for name, z in [
        ("image", i),
        ("audio", a),
        ("aligned_pair", norm(i + a)),
        ("conflicting_pair", norm(i + a.roll(24, 0))),
        ("wrong_image", i.roll(24, 0)),
        ("wrong_audio", a.roll(24, 0)),
    ]:
        logits = 16 * z @ t.T
        conf = logits.softmax(1).max(1).values
        keep = conf >= 0.60
        scores[name] = dict(
            top1=acc(logits),
            accepted=int(keep.sum()),
            correct_accepted=int((keep & (logits.argmax(1) == y)).sum()),
        )
    print(scores)
    (OUT / "sensors.json").write_text(
        json.dumps(
            dict(
                train_per_mode=len(data("train")[2]),
                test_per_mode=len(y),
                matched=count,
                scores=scores,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    model, count = train()
    quantized(model)
    evaluate(model, count)
