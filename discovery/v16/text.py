"""Fit a shared text encoder and reciprocal, one-hidden-unit passage adapters."""

from pathlib import Path
import gzip, json, re, hashlib
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parents[1] / "readings"
OUT = ROOT.parent / "work/v16final"
OUT.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(3)
D = 64


def norm(x):
    return F.normalize(x, dim=-1)


def dataset():
    raw = gzip.decompress((CORPUS / "passages.json.gz").read_bytes())
    assert (
        hashlib.sha256(raw).hexdigest()
        == "f0441e39e2bc8e523b4bacf05cf4000f6716743ad2a9cf780ebcfe913bd7254a"
    )
    rows = json.loads(raw)
    stop = set(ENGLISH_STOP_WORDS) | set(
        "thee thou thy thine ye hath doth shall unto shalt wilt thee art thus hast didst said thee says wouldst".split()
    )
    stop.discard("fire")
    tok = lambda s: [
        w for w in re.findall("[a-z]+", s.lower()) if len(w) > 1 and w not in stop
    ]
    return rows, [[tok(r[4]), tok(r[5])] for r in rows], sorted(stop)


class Network(nn.Module):
    def __init__(self, size, n, links):
        super().__init__()
        self.table = nn.Embedding(size, D, padding_idx=0, sparse=True)
        self.memory = nn.Embedding(n, 2 * D + 2, sparse=True)
        nn.init.normal_(self.memory.weight, std=0.085)
        self.links = links

    def encode(self, b):
        return norm((self.table(b) * self.idf[b, None]).sum(1))

    def linked(self, z, idx, detach=False):
        # Two trainable directed peer gates. A query trains both its local
        # adapter and the neighbouring adapters receiving its error.
        params = self.memory(self.links[idx])
        u, v, g = params.split([D, D, 2], -1)
        delta = torch.tanh((u * z[:, None, :]).sum(-1, keepdim=True)) * v
        peer = delta[:, 1:].detach() if detach else delta[:, 1:]
        mix = (peer * torch.sigmoid(g[:, 0, :, None])).mean(1)
        return norm(z + 0.36 * (delta[:, 0] + mix))


def fit(rows, tokens, ids, epochs):
    torch.manual_seed(160)
    df = Counter()
    for i in ids:
        df.update(sorted(set(tokens[i][0] + tokens[i][1])))
    vocab = [""] + [w for w, _ in df.most_common(24575)]
    ix = {w: i for i, w in enumerate(vocab)}
    idf = torch.FloatTensor(
        [0] + [np.log((1 + len(ids)) / (1 + df[w])) ** 0.68 for w in vocab[1:]]
    )
    nums = np.zeros((len(rows), 2, 32), dtype="int64")
    for i, parts in enumerate(tokens):
        for k, words in enumerate(parts):
            v = [ix.get(w, 0) for w in words[:32]]
            nums[i, k, : len(v)] = v
    data = torch.from_numpy(nums)
    allow = set(ids)
    adj = torch.tensor(
        [
            [i]
            + [j if j in allow and rows[j][:2] == r[:2] else i for j in [i - 1, i + 1]]
            for i, r in enumerate(rows)
        ]
    )
    net = Network(len(vocab), len(rows), adj)
    net.idf = idf
    opt = torch.optim.SparseAdam(
        [
            {"params": net.table.parameters(), "lr": 0.038},
            {"params": net.memory.parameters(), "lr": 0.035},
        ]
    )
    train = torch.LongTensor(ids)
    for epoch in range(epochs):
        losses = []
        for idx in train[torch.randperm(len(ids))].split(768):
            x, y = data[idx].unbind(1)
            a = net.encode(x)
            b = net.encode(y)
            target = torch.arange(len(idx))
            logits = net.linked(a, idx) @ net.linked(b, idx).T * 13
            loss = 0.5 * (
                F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
            ) + 0.45 * F.cross_entropy(13 * (a @ b.T), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print("training", len(ids), epoch, np.mean(losses), flush=True)
    return net, nums, vocab


@torch.no_grad()
def check(rows, held, net, nums):
    rng = np.random.default_rng(43)
    groups = {}
    for i in held:
        groups.setdefault(rows[i][0], []).append(i)
    hits = []
    for key, group in groups.items():
        if len(group) < 16:
            continue
        candidates = np.array(
            [
                [i, *rng.choice([j for j in group if j != i], 15, replace=False)]
                for i in group
            ]
        )
        for ids in np.array_split(candidates, 1 + len(group) // 256):
            q = nums[ids[:, 0], 0]
            b = nums[ids, 1]
            query = net.encode(torch.LongTensor(q))
            neural = (
                (
                    net.encode(torch.LongTensor(b.reshape(-1, 32))).view(
                        len(ids), 16, D
                    )
                    * query[:, None]
                )
                .sum(-1)
                .numpy()
            )
            idf = net.idf.numpy()
            lexical = np.array(
                [
                    [sum(idf[j] for j in set(a).intersection(v)) for v in bs]
                    for a, bs in zip(q, b)
                ]
            )

            def center(x):
                return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)

            score = np.stack([lexical, neural, center(lexical) + center(neural)], 1)
            # Expected top-one accuracy under uniform tie breaking.
            hits.extend(
                (
                    (score[:, :, 0] == score.max(-1))
                    / (score == score.max(-1, keepdims=True)).sum(-1)
                ).tolist()
            )
    return dict(
        n=len(hits),
        order=["idf_overlap", "shared_text", "hybrid"],
        accuracy=np.mean(hits, axis=0).tolist(),
    )


if __name__ == "__main__":
    rows, tokens, stop = dataset()
    print("rows", len(rows), flush=True)
    held = [i for i in range(len(rows)) if i % 5 == 1]
    training = [i for i in range(len(rows)) if i % 5 != 1]
    net, nums, vocab = fit(rows, tokens, training, 5)
    result = check(rows, held, net, nums)
    print("held", result, flush=True)
    (OUT / "continuation.json").write_text(json.dumps(result, indent=2))
    del net
    net, nums, vocab = fit(rows, tokens, list(range(len(rows))), 5)
    with torch.no_grad():
        vectors = []
        base = []
        for idx in torch.arange(len(rows)).split(512):
            s = net.encode(torch.LongTensor(nums[idx]).flatten(1))
            base.append(s)
            vectors.append(net.linked(s, idx))
        np.savez(
            OUT / "text.npz",
            memory=torch.cat(vectors).numpy(),
            base=torch.cat(base).numpy(),
            words=norm(net.table.weight).numpy(),
            idf=net.idf.numpy(),
        )
        (OUT / "vocab.json").write_text(json.dumps(dict(vocab=vocab, stop=stop)))
        torch.save(net.state_dict(), OUT / "passages.pt")
    print("done", flush=True)
