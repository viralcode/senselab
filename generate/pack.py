"""Assemble an offline browser/Node checkpoint. Use --unpack to audit the release."""

import base64
import json
import struct
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

labels = {
    "bible": "World English Bible",
    "quran": "Qur’an",
    "gita": "Bhagavad Gita",
    "upanishads": "Upanishads",
    "dhp": "Dhammapada",
    "tao": "Tao Te Ching",
    "analects": "Analects",
    "vedas": "Vedic hymns",
    "avesta": "Avesta",
    "buddha": "Life of Buddha",
    "hebraic": "Hebraic Literature",
    "mormon": "Book of Mormon",
    "ramayana": "Ramayana",
    "maha": "Mahabharata",
    "egypt": "Book of the Dead",
    "popol": "Popol Vuh retelling",
    "table": "Table-Talk",
    "rumi": "Rumi",
    "enoch": "1 Enoch",
    "confessions": "Confessions",
    "imitation": "Imitation of Christ",
    "carus": "Gospel of Buddha",
}
checkpoint = Path("checkpoint.js")


def pack():
    d = np.load("tokens.npz")
    net = np.load("cache/linked.npz")
    rows = json.loads(Path("../readings/passages.json").read_text())
    groups = [list(labels).index(rows[i][0]) for i in d["tr"]]
    vocab = json.loads(Path("vocab.json").read_text())
    p = dict(np.load("base.npz"))
    p["bias.tail"] = p.pop("bias")
    p.update(
        experts=(net["local"] + net["shared"]),
        bias=net["bias"],
        rows=d["tr"].astype("uint32"),
        train=d["train"],
        groups=np.array(groups, "uint8"),
    )
    arrays = [
        (k, {"float32": "f", "uint16": "h", "uint32": "i", "uint8": "b"}[str(v.dtype)], v.size)
        for k, v in p.items()
    ]
    meta = dict(
        vocab=vocab,
        titles=list(labels.values()),
        arrays=arrays,
        shapes={k: v.shape for k, v in p.items()},
    )
    header = json.dumps(meta, ensure_ascii=False).encode()
    header += b" " * (-len(header) % 4)
    binary = (
        struct.pack("<I", len(header))
        + header
        + b"".join(x.astype(x.dtype.newbyteorder("<"), copy=False).tobytes() for x in p.values())
    )
    checkpoint.write_text(
        'globalThis.senseCheckpoint="' + base64.b64encode(binary).decode() + '";\n'
    )
    # Include original model offsets for reproducibility and the two trained controls.
    extras = {}
    for mode in ["linked", "isolated", "shared"]:
        model = dict(np.load("cache/" + mode + ".npz"))
        if mode == "shared":
            model.pop("local")
        for k, v in model.items():
            extras[mode + "_" + k] = v
    np.savez_compressed("controls.npz", **extras)
    print("packed", len(binary), "bytes", sha256(binary).hexdigest())


def unpack():
    raw = base64.b64decode(checkpoint.read_text().split('"')[1], validate=True)
    i = 4 + int.from_bytes(raw[:4], "little")
    meta = json.loads(raw[4:i])
    d = {}
    for name, kind, size in meta["arrays"]:
        dtype = {"i": "<u4", "f": "<f4", "b": "u1", "h": "<u2"}[kind]
        d[name] = np.frombuffer(raw, dtype, count=size, offset=i).reshape(meta["shapes"][name])
        i += d[name].nbytes
    assert i == len(raw)
    cache = Path("cache")
    cache.mkdir(exist_ok=True)
    with np.load("tokens.npz") as tokens:
        assert np.array_equal(tokens["train"], d.pop("train")) and np.array_equal(
            tokens["tr"], d.pop("rows")
        )
    assert meta["vocab"] == json.loads(Path("vocab.json").read_text())
    others = np.load("controls.npz")
    for mode in ["linked", "isolated", "shared"]:
        model = {k.split("_", 1)[1]: others[k] for k in others if k.startswith(mode + "_")}
        if mode == "shared":
            model["local"] = np.zeros_like(others["linked_local"])
        if mode == "linked":
            assert np.array_equal(d.pop("experts"), model["shared"] + model["local"])
            assert np.array_equal(d.pop("bias"), model["bias"])
        np.savez(cache / (mode + ".npz"), **model)
    d.pop("groups")
    d["bias"] = d.pop("bias.tail")
    np.savez("base.npz", **d)


if __name__ == "__main__":
    if "--unpack" in sys.argv:
        unpack()
    else:
        pack()
