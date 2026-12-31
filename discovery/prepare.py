"""Acquire FewRel and split text, structural training signals and scoring-only labels."""

import hashlib
import json
import random
import urllib.request
from pathlib import Path

W = Path("work")
files = {
    "train": "8e9e58a05d559be773cbe18a8d4a16ba17e6d397663f9f05a056f894a94b92c1",
    "val": "76bb44c2485b6faed358a3ce040eadafcc8a8835245cd7e6afc1bef672d4a0bf",
}


def get(split):
    name = split + "_wiki.json"
    p = W / name
    if not p.exists():
        with urllib.request.urlopen(
            "https://raw.githubusercontent.com/thunlp/FewRel/master/data/" + name,
            timeout=120,
        ) as r:
            p.write_bytes(r.read())
    assert hashlib.sha256(p.read_bytes()).hexdigest() == files[split]
    return json.loads(p.read_text())


def hide(r):
    tokens = r["tokens"][:]
    h, t = r["h"][2], r["t"][2]
    i, j = h[0][0], t[0][0]
    for span in h + t:
        for k in span:
            tokens[k] = ""
    tokens[i] = " @first@ "
    tokens[j] = " @second@ "
    return " ".join(tokens)


if __name__ == "__main__":
    W.mkdir(exist_ok=True)
    train = get("train")
    val = get("val")
    assert not set(train).intersection(val)
    rng = random.Random(391)
    # Never pass source order, relation IDs, or entity spellings into the encoder.
    for name, groups in [("learn", train), ("blind", val)]:
        rows = [
            (hide(r), r["t"][1], key) for key, group in groups.items() for r in group
        ]
        rng.shuffle(rows)
        json.dump([a for a, _, _ in rows], open(W / (name + ".json"), "w"))
        if name == "learn":
            targets = {s: i for i, s in enumerate(sorted(set(s for _, s, _ in rows)))}
            json.dump([targets[s] for _, s, _ in rows], open(W / "target.json", "w"))
        else:
            json.dump([k for _, _, k in rows], open(W / "score-only.json", "w"))
        print(name, len(rows), "distinct masked strings", len(set(r[0] for r in rows)))
