"""Restore missing intermediate BPE merges, compare the old and revised tokenizers, refit the final block."""

import sys
import json
import re
import functools
import time
import os
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("..").resolve()))
from prepare import pieces
from transformer import Decoder, torch, F
from pack import pack, restore, read

R = Path("next")


def encoder(info, extra):
    words, ranks, _ = info
    ids = {w: i for i, w in enumerate(words)}
    score = dict(zip(words, ranks))
    score.update(extra)

    @functools.lru_cache(None)
    def one(w):
        seq = [(s, [ids[s]]) for s in w]
        while len(seq) > 1:
            best = -2e9
            j = -1
            for i in range(len(seq) - 1):
                z = score.get(seq[i][0] + seq[i + 1][0], -2e9)
                if z > best:
                    best = z
                    j = i
            if j < 0:
                break
            v = seq[j][0] + seq[j + 1][0]
            seq[j : j + 2] = [(v, [ids[v]] if v in ids else seq[j][1] + seq[j + 1][1])]
        return tuple(k for s, row in seq for k in row)

    return lambda text: [1] + [
        i
        for w in re.findall(r" ?[a-zA-Z]+| ?[0-9]| ?[^a-zA-Z0-9 ]| ", " " + text)
        for i in one(w)
    ]


def run():
    start = time.time()
    vocab = json.load(open("work/vocab.json"))
    words = vocab[0]
    seen = set(words)
    # Include intermediate strings that participate in constructing retained pieces.
    d = pieces()
    extra = {
        s: d[s][0]
        for w in words[3:]
        for i in range(len(w))
        for j in range(i + 2, len(w) + 1)
        if (s := w[i:j]) not in seen and s in d
    }
    (R / "merges.js").write_text(
        "globalThis.extraMerges=" + json.dumps(extra, separators=(",", ":")) + ";\n"
    )
    print("intermediate pieces", len(extra))
    enc = encoder(vocab, extra)
    print([words[i] for i in enc("Lily found a little bird with a broken wing.")])

    def recode(row):
        # Same text for both versions, including punctuation and case.
        a = row[row > 2]
        text = "".join(words[i] for i in a).strip()
        r = enc(text)
        assert "".join(words[i] for i in r[1:]).strip() == text
        if 2 in row:
            r.append(2)
        return r

    def pad(rows):
        out = np.zeros((len(rows), 257), np.int32)
        for i, r in enumerate(rows):
            out[i, : min(257, len(r))] = r[:257]
        return out

    old = np.load("work/valid.npy")[:256]
    dev = pad([recode(row) for row in old])
    rng = np.random.default_rng(514)
    ns = 4096
    train = pad(
        [recode(row) for row in np.load("work/train.npy")[rng.permutation(100000)[:ns]]]
    )
    print("reencoded", ns, round(time.time() - start, 2))

    # Limit both versions to identical character spans ending at word boundaries.
    def matched(rows):
        from prepare import tokenizer

        oldenc = tokenizer({s: (vocab[1][i], i) for i, s in enumerate(words) if i > 2})
        texts = [
            "".join(words[i] for i in r if i > 2).strip().split()[:62] for r in rows
        ]
        texts = [" ".join(a) for a in texts]
        return (
            pad(list(map(oldenc, texts))),
            pad(list(map(enc, texts))),
            sum(len(t) for t in texts),
        )

    old, dev, nchar = matched(old)

    @torch.no_grad()
    def check(tag, model, s):
        total = 0
        hit = 0
        count = 0
        for row in np.array_split(s, len(s) // 16):
            sub = torch.tensor(row[:, : np.max((row > 0).sum(1))], dtype=torch.long)
            y = sub[:, 1:]
            preds = model(sub[:, :-1])
            total += F.cross_entropy(
                preds.flatten(0, 1), y.flatten(), ignore_index=0, reduction="sum"
            ).item()
            hit += int(((preds.argmax(-1) == y) & (y != 0)).sum())
            count += int((y != 0).sum())
        print(
            tag,
            "targets",
            count,
            "chars",
            nchar,
            "nats/char",
            round(total / nchar, 7),
            "top1",
            round(hit / count, 5),
            "seconds",
            round(time.time() - start, 2),
            flush=True,
        )
        return total / nchar

    def quant(m):
        return restore(
            {k: pack(v.numpy()) for k, v in m.state_dict().items()}, Decoder()
        )

    check("previous", restore(read()["decoder"], Decoder()), old)
    m = Decoder().requires_grad_(False)
    best = check("restored", quant(m), dev)
    m.blocks[-1].requires_grad_(True)
    m.final.requires_grad_(True)
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad],
        lr=0.000018,
        weight_decay=0.01,
        fused=True,
    )

    def save(step):
        np.savez(
            R / "work" / f"top{step}.npz",
            **{
                k: v.detach().numpy()
                for k, v in m.named_parameters()
                if v.requires_grad
            },
        )

    save(0)
    picked = 0
    for step, rows in enumerate(np.split(train, ns // 16), 1):
        x = torch.tensor(rows[:, :161], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(
            m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), ignore_index=0
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step in [64, 128, 256]:
            score = check("refit" + str(step), quant(m), dev)
            if score < best:
                best = score
                picked = step
                save(step)
    print("selected", picked)
    with np.load(R / "work" / f"top{picked}.npz") as a:
        subset = {k: pack(v) for k, v in a.items()}
        np.savez(R / "refit.npz", **dict(a))
    (R / "refit.js").write_text(
        "globalThis.refitWeights=" + json.dumps(subset, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    os.chdir("..")
    run()
