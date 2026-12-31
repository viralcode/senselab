"""Reconstruct the exact input slice, reduce the vocabulary and reserve validation stories."""

import re
import struct
import hashlib
import json
import collections
import functools
import urllib.request
import unicodedata
from pathlib import Path
import numpy as np

W = Path("work")
TS = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-"
files = {
    "train.txt": (
        TS + "train.txt",
        160000000,
        "cadfeb81de5dde26e2cc37821f06ec010d720875ef29f5fcc6de72bee85e26ed",
    ),
    "valid.txt": (
        TS + "valid.txt",
        -1,
        "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
    ),
    "tiny.bin": (
        "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin",
        -1,
        "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a",
    ),
    "tok.bin": (
        "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin",
        -1,
        "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361",
    ),
}


def fetch():
    W.mkdir(exist_ok=True)
    for name, (url, n, digest) in files.items():
        path = W / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=180) as f:
                data = f.read(n)
            assert hashlib.sha256(data).hexdigest() == digest, name
            path.write_bytes(data)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def normalize(s):
    s = (
        unicodedata.normalize("NFKD", s.translate(str.maketrans("“”‘’–—", "\"\"''--")))
        .encode("ascii", "ignore")
        .decode()
    )
    return re.sub(r"\s+", " ", s).strip()


def examples(name, count, seen):
    out = []
    for text in (
        (W / name).read_bytes().decode(errors="ignore").split("<|endoftext|>")[1:-1]
    ):
        s = normalize(text)
        if not 300 <= len(s) <= 1500 or s[-1] not in '.!?"' or not s[0].isupper():
            continue
        key = hashlib.sha256(re.sub("[^a-z]", "", s.lower()).encode()).digest()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) == count:
            break
    assert len(out) == count
    return out


def pieces():
    f = open(W / "tok.bin", "rb")
    f.read(4)
    d = {}
    for i in range(32000):
        score, n = struct.unpack("<fi", f.read(8))
        s = f.read(n)
        if i > 258 and s.isascii() and s.decode().isprintable():
            d[s.decode()] = (int(score), i)
    return d


def tokenizer(d):
    @functools.lru_cache(None)
    def one(w):
        a = list(w)
        while len(a) > 1:
            best = -2000000000
            j = -1
            for i in range(len(a) - 1):
                score = d.get(a[i] + a[i + 1], (-2000000000,))[0]
                if score > best:
                    best = score
                    j = i
            if j < 0:
                break
            a[j : j + 2] = [a[j] + a[j + 1]]
        return tuple(d[x][1] for x in a)

    return lambda text: [1] + [
        x
        for w in re.findall(r" ?[a-zA-Z]+| ?[0-9]| ?[^a-zA-Z0-9 ]| ", " " + text)
        for x in one(w)
    ]


if __name__ == "__main__":
    fetch()
    seen = set()
    val = examples("valid.txt", 2000, seen)
    train = examples("train.txt", 100000, seen)
    print(
        "deduplicated stories",
        len(train),
        len(val),
        "training words",
        sum(len(s.split()) for s in train),
        flush=True,
    )
    d = pieces()
    enc = tokenizer(d)
    counts = collections.Counter(x for s in train[:20000] for x in enc(s))
    keep = sorted(d, key=lambda s: (-int(len(s) == 1), -counts[d[s][1]], d[s][1]))[
        : 4096 - 3
    ]
    parts = ["", "<s>", "</s>"] + keep
    ranks = [0] * 3 + [d[s][0] for s in keep]
    ids = [0, 1, 2] + [d[s][1] for s in keep]
    assert all(chr(i) in keep for i in range(32, 127))
    json.dump([parts, ranks, ids], open(W / "vocab.json", "w"))
    enc = tokenizer({s: (ranks[i], i) for i, s in enumerate(parts) if i >= 3})
    for label, data in [("train", train), ("valid", val)]:
        seq = np.zeros((len(data), 257), dtype=np.uint16)
        total = 0
        for i, s in enumerate(data):
            a = (enc(s) + [2])[:257]
            seq[i, : len(a)] = a
            total += len(a) - 1
        print(label, "non-padding targets", total, flush=True)
        np.save(W / (label + ".npy"), seq)
