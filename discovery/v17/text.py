"""Fit a shared text encoder and reciprocal, one-hidden-unit passage adapters."""

from pathlib import Path
import corpus, sys
import gzip, json, re, hashlib
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parents[1] / "readings"
OUT = ROOT.parent / "work/v17final"
OUT.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(3)
D = 64


def norm(x):
    return F.normalize(x, dim=-1)


def dataset():
    rows = corpus.rows()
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
        residual = delta[:, 0] + mix
        if getattr(self, "bounded", False):
            # Smoothly bound the correction to <0.22 for unit inputs.
            residual = residual / (1 + residual.square().sum(-1, keepdim=True)).sqrt()
            return norm(z + 0.22 * residual)
        return norm(z + 0.36 * residual)


def fit(rows, tokens, ids, epochs, graph="adjacent", seed=160):
    torch.manual_seed(seed)
    df = Counter()
    for i in ids:
        df.update(sorted(set(tokens[i][0] + tokens[i][1])))
    vocab = [""] + [w for w, _ in df.most_common(40959)]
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
    if graph == "self":
        adj[:, 1:] = adj[:, :1].clone()
    elif graph == "shuffled":
        # Permute the training vertices within each edition, preserving the
        # graph's degree sequence, component structure and reciprocal links.
        rng = np.random.default_rng(777)
        groups = {}
        for i in ids:
            groups.setdefault(tuple(rows[i][:2]), []).append(i)
        perm = np.arange(len(rows))
        for ids_group in groups.values():
            perm[ids_group] = rng.permutation(ids_group)
        shuffled = adj.clone()
        shuffled[perm] = torch.from_numpy(perm)[adj]
        adj = shuffled
    elif graph != "adjacent":
        raise ValueError(graph)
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
        for idx in train[torch.randperm(len(ids))].split(1024):
            x, y = data[idx].unbind(1)
            # Independently mask 12% of words so the encoder cannot always rely on a shared noun.
            x = x.masked_fill(torch.rand(x.shape) < 0.12, 0)
            y = y.masked_fill(torch.rand(y.shape) < 0.12, 0)
            a = net.encode(x)
            b = net.encode(y)
            target = torch.arange(len(idx))
            logits = net.linked(a, idx) @ net.linked(b, idx).T * 13
            loss = 0.5 * (
                F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
            ) + 0.8 * F.cross_entropy(13 * (a @ b.T), target)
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
    epochs = 8
    if "--control" in sys.argv:
        n = corpus.ORIGINAL
        net, nums, vocab = fit(
            rows[:n], tokens[:n], [i for i in training if i < n], epochs
        )
        result = check(rows, [i for i in held if i < n], net, nums)
        print("control", result, flush=True)
        (OUT / "control.json").write_text(json.dumps(result, indent=2))
        sys.exit()
    if "--deploy-only" not in sys.argv:
        net, nums, vocab = fit(rows, tokens, training, epochs)
        result = {
            group: check(rows, subset, net, nums)
            for group, subset in [
                ("original", [i for i in held if i < corpus.ORIGINAL]),
                ("extra", [i for i in held if i >= corpus.ORIGINAL]),
            ]
        }
        print("held", result, flush=True)
        (OUT / "continuation.json").write_text(json.dumps(result, indent=2))
        del net
    net, nums, vocab = fit(rows, tokens, list(range(len(rows))), epochs)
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
