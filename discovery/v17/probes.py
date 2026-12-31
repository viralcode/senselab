"""Small development probes with the correct passage given. No retrieval."""

import json, sys
from pathlib import Path
from portable_qa import TinyQA, ROOT
from corpus import rows
from train_reader import score
import numpy as np


def cases():
    data = rows()
    tests = json.loads((ROOT / "probes.json").read_text())
    result = []
    for i, q, a in tests:
        line = " ".join(data[i][4:])
        assert a in line, (i, a)
        result.append((i, q, a, line))
    return result


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "qa.gz"
    model = TinyQA(source)
    outputs = []
    for i, q, a, line in cases():
        out = model.read(q, [line])[0]
        pred = out["text"] if out["margin"] > 0 else ""
        outputs.append(
            dict(
                row=i,
                q=q,
                gold=a,
                answer=pred,
                forced=out["text"],
                margin=round(out["margin"], 4),
                em=score(pred, [a])[0],
            )
        )
    pos = [x for x in outputs if x["gold"]]
    neg = [x for x in outputs if not x["gold"]]
    stats = dict(
        answerable=len(pos),
        answered=sum(bool(x["answer"]) for x in pos),
        exact=sum(int(x["em"]) for x in pos),
        forced_exact=sum(int(score(x["forced"], [x["gold"]])[0]) for x in pos),
        unanswerable=len(neg),
        correct_refusals=sum(not x["answer"] for x in neg),
    )
    print(stats)
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "probes_results.json"
    path.write_text(json.dumps(dict(stats=stats, predictions=outputs), indent=2) + "\n")
