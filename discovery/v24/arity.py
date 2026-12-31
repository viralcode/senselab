"""Estimate positional argument count from training prompts, validate separately."""

import ast
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v23"))
from reviewer import examples
from tasks import rows


@lru_cache(None)
def arity(code):
    try:
        node = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return None
    if node.args.vararg or node.args.kwonlyargs:
        return None
    return len(node.args.args) + len(node.args.posonlyargs) - len(node.args.defaults)


def features(text):
    terms = re.findall("[a-z]+|[0-9]+", text.lower())
    return terms + [a + " " + b for a, b in pairwise(terms)]


def train(path):
    pairs = sorted(
        {(q, arity(c)) for _, q, c in examples() if arity(c) in (1, 2, 3, 4)}
    )
    train_x, train_y = zip(*pairs)
    vector = CountVectorizer(analyzer=features, binary=True, min_df=3)
    matrix = vector.fit_transform(train_x)
    learner = LogisticRegression(max_iter=300, C=0.24).fit(matrix, train_y)
    val = [
        (r["text"], arity(r["code"]))
        for r in rows(path)
        if 511 <= r["task_id"] <= 600 and arity(r["code"]) in (1, 2, 3, 4)
    ]
    vx, vy = zip(*val)
    counts = Counter(vy)
    pred = learner.predict(vector.transform(vx))
    report = {
        "pairs": len(pairs),
        "validation": len(vy),
        "correct": int(sum(pred == vy)),
        "always_one": counts[1],
    }
    print(report)
    info = {
        "report": report,
        "classes": learner.classes_.tolist(),
        "bias": learner.intercept_.tolist(),
        "w": {
            word: np.round(learner.coef_[:, i], 5).tolist()
            for word, i in sorted(vector.vocabulary_.items())
        },
    }
    (ROOT / "arity.json").write_text(json.dumps(info, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    train(Path(sys.argv[1]))
