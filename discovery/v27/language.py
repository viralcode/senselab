"""Learned English-to-English translation before the frozen Python writer."""

import json
import re
import math
from guard import validate
from pathlib import Path
import numpy as np

from env27 import ROOT
from prompts import normalize


def features(q):
    words = q.split()
    for w in words:
        yield "w:" + w, 1.0
        padded = "^" + w + "$"
        for i in range(len(padded) - 2):
            yield "c:" + padded[i : i + 3], 0.52 / math.sqrt(len(w))
    for a, b in zip(words, words[1:]):
        yield "b:" + a + " " + b, 0.72


def vector(q, index, scales):
    v = np.zeros(len(index), dtype=np.float32)
    for name, x in features(q):
        i = index.get(name)
        if i is not None:
            v[i] += x * scales[i]
    return v / max(float(np.linalg.norm(v)), 1e-6)


def clauses(q):
    q = q.strip().rstrip("?!").strip()
    if q.endswith(".") and not q.endswith(" ."):
        q = q[:-1]
    pieces = re.split(
        r"\s*(?:\b(?:and\s+)?then\b|;|\n+|,\s*(?:next|finally)\b)\s*",
        q,
        flags=re.IGNORECASE,
    )
    if not 2 <= len(pieces) <= 16:
        raise ValueError("Use 2 to 16 steps linked with then")
    for part in pieces:
        s = part.strip(" ,")
        s = re.sub(r"^(?:first|next|finally),\s*", "", s, flags=re.I)
        s = re.sub(r"(>=|<=|!=|(?<![!<>])[<>])(?=-?\d)", r"\1 ", s)
        if not s:
            raise ValueError("Empty step")
        yield normalize(s)


class Translator:
    def __init__(self, path=ROOT / "encoder.json"):
        meta = json.loads(Path(path).read_text())
        self.index = {w: i for i, w in enumerate(meta["features"])}
        self.scales = meta["scales"]
        self.groups = meta["groups"]
        self.valid = set(meta["valid"])
        self.threshold = meta["threshold"]
        self.weights = {
            k: np.asarray(w, dtype=np.float32) for k, w in meta["weights"].items()
        }

    def translate(self, text):
        w = self.weights
        v = vector(text, self.index, self.scales)
        if not np.any(v):
            raise ValueError("Unknown instruction")
        h = np.tanh(v @ w["encode"])
        h = h / max(float(np.linalg.norm(h)), 1e-6)
        logits = h @ w["decode"]
        output = []
        worst = 1.0
        start = 0
        for group in self.groups:
            values = logits[start : start + len(group)]
            start += len(group)
            j = int(values.argmax())
            prob = 1 / np.exp(values - values[j]).sum()
            worst = min(worst, float(prob))
            if not group[j]:
                break
            output.append(group[j])
        return " ".join(output), worst

    def parse(self, prompt):
        steps = []
        for i, (text, value) in enumerate(clauses(prompt), 1):
            q, confidence = self.translate(text)
            validate(text, q, self.index)
            if (
                q not in self.valid
                or confidence < self.threshold
                or q.count("@1@") != int(value is not None)
            ):
                raise ValueError(f"Uncertain about step {i}")
            steps.append((q, value))
        return steps
