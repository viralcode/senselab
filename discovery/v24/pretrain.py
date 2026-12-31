"""A mixed pilot with reuse of previously attributed code and source completion."""

import json
import random

from examples24 import ROOT


def mix(examples):
    base = ROOT.parent
    tasks = json.loads((base / "v22/training.json").read_text())
    assert all(601 <= r["id"] <= 974 for r in tasks)
    items = [(r["question"], r["code"]) for r in tasks]
    snippets = json.loads((base / "v21/programs.json").read_text())
    algorithms = json.loads((base / "v21/algorithms.json").read_text()).values()
    items.extend((r["desc"], r["code"]) for r in [*snippets, *algorithms])
    for piece in (base / "v21/examples.txt").read_text().strip().split("\n---\n"):
        q, code = piece.split("\n", 1)
        items.append((q.split("|")[0], code + "\n"))
    # A separate completion objective predicts every source token.
    raw = [("", code) for _, code in items]
    rng = random.Random(2402)
    combined = items + raw + examples
    rng.shuffle(combined)
    return combined
