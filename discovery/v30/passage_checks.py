"""Evaluate the deployed quantized readers on held-out SQuAD 2.0 paragraphs.
Only question strings and context go into Node. Answer labels remain in Python.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import string
import subprocess

from build import ROOT, load_studio
from passage_data import load, questions


def norm(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--save", type=Path)
    p.add_argument("--calibrate", action="store_true")
    args = p.parse_args()
    groups = [[], []]
    articles = (
        load(args.data, "train")[:32] if args.calibrate else load(args.data, "dev")
    )
    for par, qa in questions(articles, 4120):
        group = groups[int(qa["is_impossible"])]
        if len(group) < 300:
            group.append((par["context"], qa))
        if all(len(g) == 300 for g in groups):
            break
    examples = groups[0] + groups[1]
    payload = {
        "model": load_studio(),
        "calibrate": args.calibrate,
        "data": [[text, qa["question"]] for text, qa in examples],
    }
    pred = json.loads(
        subprocess.check_output(
            ["node", "passage_eval.cjs"], input=json.dumps(payload), text=True, cwd=ROOT
        )
    )
    if args.calibrate:
        for threshold in [2.4, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5]:
            right = bad = empty = 0
            for (_, qa), row in zip(examples, pred, strict=True):
                if row["score"] is None or row["score"] < threshold:
                    continue
                if qa["is_impossible"]:
                    empty += 1
                elif any(
                    norm(a["text"]) == norm(row["passage"]) for a in qa["answers"]
                ):
                    right += 1
                else:
                    bad += 1
            print("threshold, exact, wrong, false span:", threshold, right, bad, empty)
        return
    report = dict(
        split="dev",
        source="https://rajpurkar.github.io/SQuAD-explorer/",
        seed=4120,
        answerable=len(groups[0]),
        unanswerable=len(groups[1]),
    )
    for name in ["short", "passage", "chat"]:
        scores = collections.Counter()
        for (text, qa), p in zip(examples, pred, strict=True):
            answer = p[name]
            if answer:
                assert answer in text
            if qa["is_impossible"]:
                scores["false_span" if answer else "no_span"] += 1
            else:
                scores["proposed"] += bool(answer)
                scores["exact"] += bool(answer) and any(
                    norm(answer) == norm(a["text"]) for a in qa["answers"]
                )
        report[name] = dict(scores)
    data = json.dumps(report, indent=2)
    print(data)
    if args.save:
        args.save.write_text(data + "\n")


if __name__ == "__main__":
    run()
