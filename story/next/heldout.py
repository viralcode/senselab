"""Paired character-normalized losses for identical held-out strings."""

import os
from refit import R, encoder, Decoder, restore, read, json, np, torch, F
from pack import pack
from prepare import tokenizer

os.chdir("..")


@torch.no_grad()
def evaluate():
    data = read()
    d = json.load(open("work/vocab.json"))
    words = d[0]
    extra = json.loads((R / "merges.js").read_text().split("=", 1)[1].strip()[:-1])
    old = tokenizer({s: (d[1][i], i) for i, s in enumerate(words) if i >= 3})
    new = encoder(d, extra)
    # Score complete words on a fixed prefix of the previously designated test stories.
    rows = np.load("work/valid.npy")[256:]
    texts = [
        " ".join("".join(words[i] for i in r if i > 2).strip().split()[:62])
        for r in rows
    ]
    a = np.load(R / "refit.npz")
    revised = dict(data["decoder"])
    for k in a:
        revised[k] = pack(a[k])
    out = {}
    for label, encode, w in [
        ("previous", old, data["decoder"]),
        ("revised", new, revised),
    ]:
        m = restore(w, Decoder())
        values = []
        for i in range(0, len(texts), 16):
            seq = [encode(s) for s in texts[i : i + 16]]
            for ss, ids in zip(texts[i : i + 16], seq):
                assert "".join(words[j] for j in ids[1:]) == " " + ss
            x = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(v) for v in seq], batch_first=True
            )
            logits = m(x[:, :-1])
            ce = F.cross_entropy(
                logits.transpose(1, 2), x[:, 1:], ignore_index=0, reduction="none"
            )
            values.extend(ce.double().sum(1).tolist())
        out[label] = np.array(values)
        print(
            label,
            len(values),
            sum(map(len, texts)),
            sum(values) / sum(map(len, texts)),
            flush=True,
        )
    out["chars"] = np.array([len(s) for s in texts])
    np.savez_compressed(R / "heldout.npz", **out)
    rng = np.random.default_rng(711)
    idx = rng.integers(len(texts), size=(2000, len(texts)))
    changes = 100 * (out["revised"][idx].sum(1) / out["previous"][idx].sum(1) - 1)
    print(
        "percent change",
        100 * (out["revised"].sum() / out["previous"].sum() - 1),
        "interval",
        np.percentile(changes, [2.5, 97.5]),
    )


evaluate()
