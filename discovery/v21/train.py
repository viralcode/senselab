"""Train a SenseLab token expert directly from paired examples."""

import torch, json, random, sys, time, math
import numpy as np
from torch import nn
from torch.nn import functional as F
from data import R, pieces, features, loop_examples


def fit(
    name,
    pairs,
    epochs,
    width=144,
    channels=96,
    embed=16,
    span=8,
    position=0,
    threads=4,
    lr=0.006,
    *,
    output_dir=R,
):
    torch.manual_seed(213)
    torch.set_num_threads(threads)
    start = time.time()
    pairs = list(pairs)

    def enrich(q):
        terms = features(q)
        if name == "chains":
            import re

            for n, part in enumerate(re.split(r"\b(?:and then|then|and)\b", q.lower())):
                terms.extend(str(n) + ":" + word for word in re.findall("[a-z]+", part))
        return terms

    examples = [(enrich(q), pieces(code)) for q, code in pairs]
    words = sorted({w for q, s in examples for w in q})
    tokens = ["<end>"] + sorted({w for q, s in examples for w in s})
    ix = {k: i + 1 for i, k in enumerate(words)}
    ti = {k: i for i, k in enumerate(tokens)}
    pad = nn.utils.rnn.pad_sequence
    X = pad([torch.tensor([ix[w] for w in q]) for q, s in examples], batch_first=True)
    Y = pad(
        [torch.tensor([ti[w] for w in s] + [0]) for q, s in examples],
        batch_first=True,
        padding_value=-1,
    )
    nl = torch.tensor([int(t.startswith("\n")) for t in tokens])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.word = nn.Embedding(len(words) + 1, channels, padding_idx=0)
            nn.init.normal_(self.word.weight, std=0.066)
            self.word.weight.data[0].zero_()
            self.peer = nn.Linear(channels // 4, channels // 4, bias=False)
            self.gate = nn.Parameter(torch.full((4, 4), -1.5))
            self.tok = nn.Embedding(len(tokens), embed)
            if position:
                self.pos = nn.Embedding(Y.size(1), position)
            self.a = nn.Linear(channels + span * embed + position, width)
            self.b = nn.Linear(width, len(tokens))

        def forward(self, q, y):
            v = self.word(q).sum(1).view(-1, 4, channels // 4)
            z = v + torch.sigmoid(self.gate) @ torch.tanh(self.peer(v))
            h = torch.tanh(z.flatten(1))
            prev = F.pad(y.clamp(min=0), (span, 0)).unfold(1, span, 1)[:, :-1]
            valid = y.ne(-1).nonzero()
            i, j = valid.T
            x = self.tok(prev[i, j]).flatten(1)
            if position:
                loc = nl[prev[:, :, -1]].cumsum(1)[i, j] if name == "chains" else j
                x = torch.cat([x, self.pos(loc)], 1)
            a = F.linear(h, self.a.weight[:, :channels], self.a.bias)[i] + F.linear(
                x, self.a.weight[:, channels:]
            )
            return self.b(F.relu(a)), y[i, j]

    m = Model()
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    stats = dict(
        pairs=len(pairs),
        unique_prompts=len(set(q for q, c in pairs)),
        programs=len(set(c for q, c in pairs)),
        vocab=len(tokens),
        max_len=Y.size(1),
        parameters=sum(p.numel() for p in m.parameters()),
        epochs=[],
    )
    print(name, stats, len(words), flush=True)
    for e in range(epochs):
        if e in (int(epochs * 0.58), int(epochs * 0.83)):
            for g in opt.param_groups:
                g["lr"] *= 0.42
        total = loss = wrong = 0
        for b in torch.randperm(len(X)).split(128 if position else 192):
            q, y = X[b], Y[b]
            if e < int(epochs * 0.68):
                q = q.masked_fill(torch.rand(q.shape) < 0.027, 0)
            pred, ref = m(q, y)
            L = F.cross_entropy(pred, ref)
            opt.zero_grad()
            L.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
            total += len(ref)
            loss += L.item() * len(ref)
            wrong += int((pred.detach().argmax(-1) != ref).sum())
        row = dict(epoch=e + 1, tokens=total, loss=round(loss / total, 6), wrong=wrong)
        stats["epochs"].append(row)
        print(name, int(time.time() - start), row, flush=True)
        if (e + 1) % 5 == 0 or e == epochs - 1:
            # Compact storage. Preserve the learned matrices as float32.
            temp = output_dir / (name + ".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(
                    f, **{k: v.detach().numpy() for k, v in m.state_dict().items()}
                )
            temp.replace(output_dir / (name + ".npz"))
            (output_dir / (name + ".json")).write_text(
                json.dumps(
                    dict(tokens=tokens, words=words, span=span, stats=stats),
                    separators=(",", ":"),
                )
            )


if __name__ == "__main__":
    if sys.argv[1] == "loops":
        fit("loops", loop_examples(), 17, threads=4)
    else:
        from everyday import everyday_examples

        fit(
            "general",
            everyday_examples(),
            35,
            224,
            160,
            24,
            10,
            32,
            threads=4,
            lr=0.004,
        )
