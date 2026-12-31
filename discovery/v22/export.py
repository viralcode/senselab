"""Flatten float32 matrices for browser inference. No source program goes into the archive."""

from pathlib import Path
import json, numpy as np, struct
from data import R

LABELS = [
    "gate",
    "general",
    "practical",
    "algos",
    "arrays",
    "loops",
    "chains",
    "selector",
    "steps",
    "tasks",
    "guide",
]


def pack(labels=LABELS):
    meta = {}
    payload = bytearray()
    for name in labels:
        root = (
            R if name in ("selector", "steps", "tasks", "guide") else R.parent / "v21"
        )
        m = json.loads((root / (name + ".json")).read_text())
        if name == "selector":
            m["counts"] = json.loads((R / "counts.json").read_text())
        if "stats" in m:
            m["stats"] = {k: v for k, v in m["stats"].items() if k != "epochs"}
        m["ranges"] = {}
        with np.load(root / (name + ".npz"), allow_pickle=False) as weights:
            for k, w in weights.items():
                m["ranges"][k] = [len(payload) // 4, *w.shape]
                payload += w.astype("<f4").tobytes()
        meta[name] = m
    h = json.dumps(meta, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 4)
    return struct.pack("<I", len(h)) + h + payload


if __name__ == "__main__":
    import sys

    Path(sys.argv[1]).write_bytes(pack(sys.argv[2:] or LABELS))
