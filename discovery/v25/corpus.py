"""Stream distinct programs, build memory-mapped shards and quarantine held-out tasks."""

import argparse
import hashlib
import json
import math
import os
import sys
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from common import V24

# isort: split
from examples24 import Codec, lex, records
from pretrain import mix

# Each workflow chooses one operation per stage. The integer index encodes
# the full sequence, so parallel workers need no shared set of program bodies.
NUMBERS = [
    ("copy the numbers", "list(data)"),
    ("flatten the rows", "[v for row in data for v in row]"),
    ("take the length of each word", "[len(s) for s in data]"),
    ("sum each row", "[sum(row) for row in data]"),
    ("count characters per line after trimming", "[len(s.strip()) for s in data]"),
    (
        "take the absolute differences of adjacent values",
        "[abs(b-a) for a,b in zip(data,data[1:])]",
    ),
    ("read the scores from the records", '[row["score"] for row in data]'),
    ("extract the last number from each nonempty row", "[r[-1] for r in data if r]"),
    ("count nonzero entries in each row", "[sum(v != 0 for v in r) for r in data]"),
    ("parse each string as an integer", "[int(s) for s in data]"),
]
STRINGS = [
    ("trim each word", "[s.strip() for s in data]"),
    ("split the text on whitespace", "data.split()"),
    ("flatten the lists of strings", "[s for row in data for s in row]"),
    ("split the text on commas", 'data.split(",")'),
    ("get names from the records", '[r["name"] for r in data]'),
    (
        "extract the first word of each nonblank line",
        "[s.split()[0] for s in data if s.strip()]",
    ),
    ("split the text into lines", "data.splitlines()"),
    ("convert each value to text", "[str(v) for v in data]"),
]
ORDER = [
    ("reverse the order", "v[::-1]"),
    ("sort ascending", "sorted(v)"),
    ("sort descending", "sorted(v, reverse=True)"),
    ("keep first occurrences", "list(dict.fromkeys(v))"),
    ("take alternate entries starting at the first", "v[::2]"),
    ("take alternate entries starting at the second", "v[1::2]"),
    ("rotate left once", "v[1:] + v[:1]"),
    ("rotate right once", "v[-1:] + v[:-1]"),
]
for n in [2, 3, 4, 5, 7, 9, 12, 15]:
    ORDER.extend(
        [
            (f"take the first {n} entries", f"v[:{n}]"),
            (f"take the last {n} entries", f"v[-{n}:]"),
        ]
    )
END = [
    ("return the list", "v"),
    ("count distinct entries", "len(set(v))"),
    ("return consecutive pairs", "list(zip(v,v[1:]))"),
    ("pair each item with its zero based index", "list(enumerate(v))"),
    ("get the first entry or None", "v[0] if v else None"),
    ("get the last entry or None", "v[-1] if v else None"),
    ("return frequencies", "{x: v.count(x) for x in v}"),
]
NUM_END = END + [
    ("sum the results", "sum(v)"),
    ("return the mean or None", "sum(v)/len(v) if v else None"),
    ("return prefix sums", "[sum(v[:i+1]) for i in range(len(v))]"),
    ("return successive differences", "[b-a for a,b in zip(v,v[1:])]"),
]
TEXT_END = END + [
    ("join with commas", '",".join(v)'),
    ("join with spaces", '" ".join(v)'),
    ("return word lengths", "[len(s) for s in v]"),
]
NF = []
NM = []
TF = []
TM = []
for n in [-17, -5, -1, 0, 1, 2, 3, 4, 7, 10, 16, 30, 50, 100]:
    for op, label in [
        (">", "above"),
        ("<", "below"),
        (">=", "at least"),
        ("<=", "at most"),
        ("!=", "different from"),
    ]:
        NF.append((f"keep numbers {label} {n}", f"[x for x in v if x {op} {n}]"))
    if n > 1:
        NF.append((f"remove multiples of {n}", f"[x for x in v if x % {n}]"))
        NM.extend(
            [
                (f"multiply each by {n}", f"[x * {n} for x in v]"),
                (f"floor divide by {n}", f"[x // {n} for x in v]"),
                (f"add {n} to each", f"[x + {n} for x in v]"),
                (f"subtract {n} from each", f"[x - {n} for x in v]"),
            ]
        )
NM.extend(
    [
        ("square each number", "[x*x for x in v]"),
        ("negate each number", "[-x for x in v]"),
        ("take absolute values", "[abs(x) for x in v]"),
    ]
)
for c in "aeioustn.-_012":
    TF.extend(
        [
            (f"keep strings containing {c}", f'[s for s in v if "{c}" in s]'),
            (
                f"remove strings starting with {c}",
                f'[s for s in v if not s.startswith("{c}")]',
            ),
        ]
    )
    TM.extend(
        [
            (f"remove all occurrences of {c}", f'[s.replace("{c}", "") for s in v]'),
            (f"strip {c} from both ends", f'[s.strip("{c}") for s in v]'),
        ]
    )
for n in range(1, 12):
    TF.extend(
        [
            (f"keep strings longer than {n}", f"[s for s in v if len(s) > {n}]"),
            (f"keep strings shorter than {n}", f"[s for s in v if len(s) < {n}]"),
        ]
    )
    TM.extend(
        [
            (f"trim each to its first {n} characters", f"[s[:{n}] for s in v]"),
            (f"keep the last {n} characters of each string", f"[s[-{n}:] for s in v]"),
        ]
    )
TM.extend(
    [
        ("lowercase the strings", "[s.lower() for s in v]"),
        ("uppercase the strings", "[s.upper() for s in v]"),
        ("reverse each string", "[s[::-1] for s in v]"),
    ]
)
BANKS = ((NUMBERS, NF, NM, ORDER, NUM_END), (STRINGS, TF, TM, ORDER, TEXT_END))
SIZES = [math.prod(map(len, bank)) for bank in BANKS]
STRIDE = 1000003
assert all(math.gcd(n, STRIDE) == 1 for n in SIZES)


def program(i):
    family = i % 2
    if i < 0 or i // 2 >= SIZES[family]:
        raise ValueError("Unique program space exhausted")
    address = (i // 2 * STRIDE + 117) % SIZES[family]
    parts = []
    for group in BANKS[family]:
        address, k = divmod(address, len(group))
        parts.append(group[k])
    return parts


def render(parts):
    q = " then ".join(a for a, b in parts)
    code = (
        "def transform(data):\n"
        + "".join("    v = " + b + "\n" for a, b in parts[:-1])
        + "    return "
        + parts[-1][1]
        + "\n"
    )
    return q, code


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def legacy():
    yield from dict.fromkeys(mix(records()))


def vocabulary():
    prior = json.loads((V24 / "pilot.json").read_text())["words"]
    found = Counter()
    for q, c in legacy():
        for s in [q, c]:
            found.update(lex(s))
    for family in BANKS:
        for choices in family:
            for q, c in choices:
                for s in [q, " " + q, " " + c]:
                    found.update(lex(s))
    found.update(lex("def transform(data):\n    v = x\n    return x then "))
    known = set(prior)
    return (
        prior
        + [word for word, count in found.most_common() if word not in known][:2048]
    )


def encode_program(codec):
    enc = lru_cache(maxsize=4096)(codec.encode)
    head = enc("def transform(data):\n    ")

    def encode(parts):
        x = [1]
        for j, (a, b) in enumerate(parts):
            x += enc((" then " if j else "") + a)
        offset = len(x)
        x.append(2)
        x += head
        for j, (a, b) in enumerate(parts):
            x += enc(
                ("return " if j == 4 else "v = ") + b + ("\n" if j == 4 else "\n    ")
            )
        x.append(3)
        return x, offset

    return encode


def write_shard(job):
    folder, index, shards, target, words = job
    codec = Codec(words)
    fast = encode_program(codec)
    stem = folder / f"block-{index:03d}"
    tokens = array("H")
    offsets = array("I")
    rows = 0
    supervised = 0
    if sys.byteorder != "little" or tokens.itemsize != 2 or offsets.itemsize != 4:
        raise RuntimeError("Requires little-endian uint16/32")

    def put(ids, start):
        nonlocal supervised
        if len(tokens) + len(ids) > target:
            return False
        offsets.extend([len(tokens), start])
        tokens.extend(ids)
        supervised += len(ids) - start - 1
        return True

    real = 0
    if not index:
        for q, c in legacy():
            ids, start = codec.row(q, c) if q else ([7] + codec.encode(c) + [3], 0)
            if len(ids) <= 2048 and put(ids, start):
                real += 1
            if len(tokens) >= target // 10:
                break
    while len(tokens) < target:
        uid = index + rows * shards
        parts = program(uid)
        x, first = fast(parts)
        if rows % 20000 == 0:
            q, c = render(parts)
            if codec.decode(x[1:first]) != q or codec.decode(x[first + 1 : -1]) != c:
                raise ValueError("Encoding mismatch")
            compile(c, "generated", "exec")
        if not put(x, first):
            break
        rows += 1
    files = {}
    for suffix, buf in [("ids", tokens), ("idx", offsets)]:
        file = stem.with_suffix("." + suffix)
        tmp = file.with_suffix("." + suffix + ".tmp")
        with open(tmp, "wb") as f:
            buf.tofile(f)
        os.replace(tmp, file)
        files[file.name] = digest(file)
    return {
        "stem": stem.name,
        "rows": rows + real,
        "legacy_rows": real,
        "tokens": len(tokens),
        "targets": supervised,
        "sha256": files,
    }


def prepare(folder, budget, shards, workers):
    if min(workers, shards) < 1 or budget < shards * 1024 or budget > shards * 2**31:
        raise ValueError("Choose a sensible shard size")
    folder.mkdir(parents=True, exist_ok=False)
    words = vocabulary()
    (folder / "vocab.json").write_text(json.dumps(words, separators=(",", ":")))
    jobs = [(folder, i, shards, budget // shards + 256, words) for i in range(shards)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        blocks = []
        for item in pool.map(write_shard, jobs):
            blocks.append(item)
            print(item["stem"], item["tokens"], flush=True)
    info = {
        k: sum(r[k] for r in blocks)
        for k in ["tokens", "targets", "rows", "legacy_rows"]
    }
    if info["tokens"] < budget:
        raise RuntimeError("Incomplete token budget")
    print(info, "vocab", len(words))
    info.update(
        vocab_sha256=digest(folder / "vocab.json"),
        blocks=blocks,
        requested=budget,
        version=1,
    )
    (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, default=500_000_000)
    p.add_argument("--shards", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    prepare(a.folder, a.tokens, a.shards, a.workers)
