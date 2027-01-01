"""A connected prompt encoder and causal Python decoder, trained jointly."""

import argparse, json, math, time
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from data29 import build, features, pieces, fingerprint, STOP, NORMALIZE


class Writer(nn.Module):
    def __init__(self, words, tokens, width=160, hidden=256, span=9, positions=112):
        super().__init__()
        self.span = span
        self.words = nn.Embedding(words + 1, width, padding_idx=0)
        nn.init.normal_(self.words.weight, std=0.055)
        with torch.no_grad():
            self.words.weight[0].zero_()
        self.route = nn.Linear(width, 4)
        self.peers = nn.Linear(width // 4, width // 4, bias=False)
        self.links = nn.Parameter(torch.zeros(4, 4))
        self.tokens = nn.Embedding(tokens, 20)
        self.positions = nn.Embedding(positions, 32)
        self.goal = nn.Linear(width, hidden)
        self.context = nn.Linear(20 * span + 32 + 20, hidden, bias=False)
        self.predict = nn.Linear(hidden, tokens)
        self.intent = nn.Linear(width, tokens)
        nn.init.zeros_(self.route.weight)
        nn.init.zeros_(self.route.bias)
        self.connected = True

    def encode(self, x):
        v = self.words(x).sum(1)
        if not self.connected:
            return v.tanh()
        groups = v.reshape(len(v), 4, -1)
        # Each specialist receives gradients from all the other recipient groups.
        a = (self.links - 4 * torch.eye(4, device=v.device)).softmax(-1)
        msg = a @ self.peers(groups).tanh()
        return (
            (groups + 0.7 * msg * self.route(v).sigmoid().unsqueeze(-1))
            .flatten(1)
            .tanh()
        )

    def forward(self, x, y):
        plan = self.encode(x)
        rows, steps = y.ne(-1).nonzero().T
        prev = F.pad(y.clamp(min=0), (self.span, 0)).unfold(1, self.span, 1)[:, :-1]
        prefix = self.tokens(prev[:, :, -1]).cumsum(1)
        state = prefix[rows, steps] / (steps[:, None] + 1).sqrt()
        inp = torch.cat(
            [self.tokens(prev[rows, steps]).flatten(1), self.positions(steps), state], 1
        )
        hidden = self.goal(plan)[rows] + self.context(inp)
        logits = self.predict(F.relu(hidden))
        # Auxiliary bag of target tokens, discarded at inference.
        present = torch.zeros(len(y), logits.shape[-1], device=x.device)
        present.scatter_(1, y.clamp(min=0), 1.0)
        aux = F.binary_cross_entropy_with_logits(
            self.intent(plan), present, pos_weight=torch.tensor(6.0, device=x.device)
        )
        target = y[rows, steps]
        return (
            F.cross_entropy(logits, target) + 0.25 * aux,
            (logits.detach().argmax(1) != target).sum(),
            target.numel(),
        )


def save(net, meta, out):
    arrays = {}
    scales = {}
    for name, tensor in net.state_dict().items():
        if name.startswith("intent."):
            continue
        a = tensor.detach().cpu().numpy()
        if a.ndim == 2:
            scales[name] = float(np.abs(a).max()) / 127 or 1
            a = np.round(a / scales[name]).astype("int8")
        arrays[name] = a
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(
        json.dumps(dict(**meta, scales=scales), separators=(",", ":")) + "\n"
    )


def train(
    rows, counts, out, epochs=38, threads=3, device="cpu", dense=False, seed=2911
):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    vocab = Counter(w for q, c in rows for w in features(q))
    words = sorted(
        w
        for w, n in vocab.items()
        if n >= 2 or (" " not in w and not w.startswith("~"))
    )
    tokens = ["<eos>"] + sorted({w for q, c in rows for w in pieces(c)})
    wi = {k: v for v, k in enumerate(words, 1)}
    ti = {k: v for v, k in enumerate(tokens)}
    xs = []
    ys = []
    for q, c in rows:
        xs.append(
            torch.tensor([wi[w] for w in features(q) if w in wi], dtype=torch.long)
        )
        ys.append(torch.tensor([ti[w] for w in pieces(c)] + [0]))
    pad = nn.utils.rnn.pad_sequence
    X = pad(xs, batch_first=True).to(device)
    Y = pad(ys, batch_first=True, padding_value=-1).to(device)
    model = Writer(len(words), len(tokens)).to(device)
    model.connected = not dense
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0045, betas=(0.9, 0.98), weight_decay=0.01
    )
    meta = dict(
        tokens=tokens,
        words=words,
        normal=NORMALIZE,
        stop=STOP,
        connected=not dense,
        span=model.span,
        statistics=dict(
            counts=counts,
            pairs=len(rows),
            programs=len(set(c for q, c in rows)),
            seed=seed,
            sha256=fingerprint(rows),
            parameters=sum(
                p.numel()
                for name, p in model.named_parameters()
                if not name.startswith("intent.")
            ),
            history=[],
        ),
    )
    print(meta["statistics"], X.shape, Y.shape, len(tokens), flush=True)
    start = time.monotonic()
    for epoch in range(epochs):
        lr = 0.0045 * (0.15 + 0.85 * (1 + math.cos(math.pi * epoch / epochs)) / 2)
        for g in opt.param_groups:
            g["lr"] = lr
        errors = 0
        total = 0
        ls = 0
        for batch in torch.randperm(len(X), device=device).split(96):
            x = X[batch]
            x = x.masked_fill(
                torch.rand(x.shape, device=device)
                < (0.12 if epoch < epochs * 0.8 else 0.035),
                0,
            )
            loss, err, n = model(x, Y[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += n
            errors += int(err)
            ls += loss.item() * n
        rec = dict(
            epoch=epoch + 1,
            positions=total,
            wrong=errors,
            objective=round(ls / total, 6),
        )
        meta["statistics"]["history"].append(rec)
        print(rec, round(time.monotonic() - start, 1), flush=True)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            save(model, meta, out)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--epochs", type=int, default=38)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dense", action="store_true")
    train(*build(), **vars(p.parse_args()))
