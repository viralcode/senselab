"""Frozen comparisons of greedy decoding. Keep these examples out of all updates."""

import argparse
import hashlib
import json
import operator
import random
from collections import Counter
from pathlib import Path

import torch

from common import ROOT, V24

# isort: split
from examples24 import HOLD, NAMES, WORDS
from measure import execute, predict, preload, suite

from inference import decode, open_writer
from workflows import pipelines


def transfer():
    rng = random.Random(25771)
    predicates = (
        operator.gt,
        operator.lt,
        operator.ge,
        operator.le,
        operator.eq,
        operator.ne,
    )
    transforms = (
        int,
        lambda x: x * x,
        lambda x: x * x * x,
        abs,
        lambda x: x + x,
        lambda x: x + 1,
        lambda x: x - 1,
        operator.neg,
    )
    for i, j in sorted(HOLD):
        for verb, combine in [
            ("return", list),
            ("sum", sum),
            ("sort", sorted),
            ("find the minimum of", lambda a: min(a, default=None)),
            ("find the maximum of", lambda a: max(a, default=None)),
        ]:
            for n in (37, -23):
                q = f"working with numbers {WORDS[i]} {n}, please {verb} their {NAMES[j]}"
                arrays = [
                    [],
                    [n],
                    [n - 1, n, n + 1],
                    [n - 5, n - 2],
                    [n + 3, n + 1],
                    [n, n, 0, n],
                ]
                arrays.extend(
                    [[rng.randint(-90, 90) for _ in range(12)] + [n] for _ in range(9)]
                )
                checks = []
                for xs in arrays:
                    ans = combine([transforms[j](x) for x in xs if predicates[i](x, n)])
                    checks.append(f"assert solve({xs!r}) == {ans!r}")
                yield q, checks


def audit(control):
    torch.set_num_threads(1)
    lib = preload()

    def judge(code, checks):
        return execute(lib, code, {"test_setup_code": "", "test_list": checks})

    tasks = [list(suite(i)) for i in range(3)] + [list(transfer())]
    report = {}
    for label, path in [
        ("previous", V24 / "adapted"),
        ("no_replay", control / "policy"),
        ("policy", ROOT / "policy"),
    ]:
        model, codec = open_writer(path)
        outcomes = {}
        for name, group in zip(
            ["direct", "paraphrase", "transfer", "fresh"], tasks, strict=True
        ):
            drafts = predict(model, codec, [q for q, c in group])
            statuses = [
                judge(code, c) for code, (q, c) in zip(drafts, group, strict=True)
            ]
            outcomes[name] = {
                "counts": dict(Counter(statuses)),
                "status": statuses,
                "sha256": hashlib.sha256(json.dumps(drafts).encode()).hexdigest(),
            }
        report[label] = outcomes
        print(label, [x["counts"] for x in outcomes.values()], flush=True)
    manifest = json.loads((ROOT / "corpus-manifest.json").read_text())
    blocks = manifest["blocks"]
    if max(b["rows"] - b["legacy_rows"] for b in blocks) * len(blocks) > 6_000_000:
        raise ValueError("Evaluation split overlaps corpus")
    large, vocab = open_writer(ROOT / "writer")
    logs = []
    for uid in range(6_000_000, 6_000_016):
        q, checks, reference = pipelines(uid)
        if judge(reference, checks) != "pass":
            raise RuntimeError("Reference failed")
        code = next(decode(large, vocab, q, limit=160, copy=False))[0]
        logs.append(
            {
                "uid": uid,
                "prompt": q,
                "code": code,
                "status": judge(code, checks),
                "exact": code == reference,
            }
        )
    counts = dict(Counter(item["status"] for item in logs))
    print("large", counts, flush=True)
    report["large"] = {"counts": counts, "workflows": logs}
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    audit(p.parse_args().control)
