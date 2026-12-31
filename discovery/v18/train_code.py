"""Token-by-token neural recall of small Python functions with linked lesson adapters."""

import torch, re, json, math, random
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "work/v18"
W.mkdir(parents=True, exist_ok=True)
D = 64


def tensor(x):
    return x.detach().cpu().numpy().round(6).tolist()


def pieces(s):
    return re.findall(r"[a-zA-Z_]\w*|\d+| +|\n|[^\n ]", s)


def connect(rows):
    docs = [
        r["name"].replace("_", " ")
        + " "
        + r["desc"]
        + " "
        + r["title"]
        + " "
        + r["code"]
        for r in rows
    ]
    matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(docs)
    score = (matrix @ matrix.T).toarray()
    np.fill_diagonal(score, -1)
    return torch.tensor(np.argsort(-score, axis=1)[:, :3].copy())


class LearnedLibrary(nn.Module):
    def __init__(self, rows, size, n):
        super().__init__()
        self.key = nn.Parameter(torch.randn(len(rows), D) * 0.2)
        self.u = nn.Parameter(torch.randn(len(rows), D) * 0.12)
        self.v = nn.Parameter(torch.randn(len(rows), D) * 0.12)
        self.gate = nn.Parameter(torch.zeros(len(rows), 3))
        self.links = connect(rows)
        self.prev = nn.Embedding(size, 48)
        self.pos = nn.Embedding(n, 96)
        self.fc = nn.Linear(D + 48 + 96, 192)
        self.out = nn.Linear(192, size)

    def latent(self, detach=False):
        # Each experience applies its own rank-one transform. The neighboring
        # transforms see the same input and receive gradients through edge gates.
        ix = self.links
        peer = (
            torch.tanh((self.u[ix] * self.key[:, None]).sum(-1))[:, :, None]
            * self.v[ix]
        )
        if detach:
            peer = peer.detach()
        own = torch.tanh((self.u * self.key).sum(-1, keepdim=True)) * self.v
        mix = (peer * torch.sigmoid(self.gate)[:, :, None]).mean(1)
        return self.key + own + mix

    def forward(self, idx, position, prev):
        return self.out(
            F.relu(
                self.fc(
                    torch.cat(
                        [self.latent()[idx], self.pos(position), self.prev(prev)], -1
                    )
                )
            )
        )


def fit():
    torch.manual_seed(1802)
    torch.set_num_threads(4)
    data = json.loads((ROOT / "programs.json").read_text())
    sequences = [pieces(r["code"]) for r in data]
    assert all("".join(s) == r["code"] for s, r in zip(sequences, data))
    tokens = ["<end>"] + sorted(set(sum(sequences, [])))
    ti = {t: i for i, t in enumerate(tokens)}
    batch = []
    for i, s in enumerate(sequences):
        stream = [0] + [ti[w] for w in s] + [0]
        batch.extend((i, j, p, v) for j, (p, v) in enumerate(zip(stream, stream[1:])))
    idx, pos, prev, y = torch.tensor(batch).T
    n = int(pos.max()) + 1
    model = LearnedLibrary(data, len(tokens), n)
    for detach in [False, True]:
        model.zero_grad()
        model.latent(detach)[0].sum().backward()
        assert model.v.grad[0].abs().sum() > 0
        assert bool((model.v.grad[model.links[0]].abs().sum(-1) > 0).all()) != detach
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    hist = []
    print(len(data), len(tokens), n, len(y), flush=True)
    for step in range(1600):
        out = model(idx, pos, prev)
        loss = F.cross_entropy(out, y)
        correct = int((out.argmax(1) == y).sum())
        best = out.topk(2, dim=1).values
        margin = float((best[:, 0] - best[:, 1]).detach().min())
        if step % 50 == 0 or (correct == len(y) and margin > 3):
            hist.append([step, loss.item(), correct, margin])
            print(hist[-1], flush=True)
        if correct == len(y) and margin > 3:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert correct == len(y)
    from safetensors.torch import save_file

    save_file(model.state_dict(), W / "decoder.safetensors")
    exclude = {"code", "aliases"}
    d = dict(
        lessons=[{k: v for k, v in r.items() if k not in exclude} for r in data],
        tokens=tokens,
        links=model.links.tolist(),
        context=tensor(model.latent()),
        gate=tensor(torch.sigmoid(model.gate)),
        weights={k: tensor(v) for k, v in model.state_dict().items() if "." in k},
    )
    (ROOT / "decoder.json").write_text(json.dumps(d, separators=(",", ":")))
    (ROOT / "decoder_metrics.json").write_text(
        json.dumps(
            dict(
                history=hist,
                steps=step,
                parameters=sum(p.numel() for p in model.parameters()),
                tokens=len(y),
                classes=len(data),
                vocab=len(tokens),
                max_length=n,
                peer_check=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    fit()
