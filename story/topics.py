"""Compact content vocabulary and semantic directions from the embedding table."""

import json
import numpy as np
from prepare import W

parts, _, ids = json.load(open(W / "vocab.json"))
terms = np.load(W / "train.npy", mmap_mode="r")
freq = np.bincount(terms.ravel(), minlength=len(parts))
skip = set(
    """the and that this has was day saw one said they little their but for all then she him out them over into his her with you are would together could should upon once time there when were very have had not did from too what can some wanted like got how every who your let where now will went off only our come came about looked just other back more yet here than after because why which get make made thing first again down ever around know thought see way""".split()
)
eligible = [
    i
    for i, p in enumerate(parts)
    if p.startswith(" ")
    and p[1:].islower()
    and p[1:].isalpha()
    and len(p) >= 4
    and p.strip() not in skip
]
words = sorted(eligible, key=lambda i: -freq[i])[:1536]
print("topic tokens", len(words), [parts[i] for i in words[:22]])
lut = np.zeros(len(parts), np.int32)
for j, i in enumerate(words, 1):
    lut[i] = j
for i, p in enumerate(parts):
    if not lut[i] and p.lower() in parts:
        lut[i] = lut[parts.index(p.lower())]
e = (
    np.fromfile(W / "tiny.bin", "<f4", count=32000 * 288, offset=28)
    .reshape(-1, 288)[np.array(ids)[words]]
    .astype(float)
)
e -= e.mean(0)
v = np.linalg.eigh(e.T @ e)[1][:, -32:]
v *= np.sign(v[np.argmax(abs(v), 0), np.arange(32)])
emb = e @ v
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
meta = dict(
    words=[0] + words,
    lut=lut.tolist(),
    weight=[0] + np.log(1 + 1e5 / freq[words]).round(4).tolist(),
    vec=[0] * 32 + np.rint(emb * 127).astype(int).ravel().tolist(),
)
json.dump(meta, open(W / "meta.json", "w"))
for split in ["train", "valid"]:
    (W / (split + ".raw")).write_bytes(np.load(W / (split + ".npy")).tobytes())
