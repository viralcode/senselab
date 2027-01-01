"""Original v25 judge, held-out combinations, and independent counterfactual tests."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch

from paths26 import ROOT, V25

# isort: split
from measure import execute, preload
from workflows import pipelines

from prompts import normalize, split
from writer26 import assemble, open_writer, spans


def independent():
    rng = random.Random(260912)
    for n in (13, 19, 23, 37, 43, 61):
        arrays = [[], [n, n + 1, n - 1], [-3, -1, n, 0, n, 90]]
        arrays.extend([[rng.randrange(-90, 130) for _ in range(14)] for _ in range(7)])
        # New clause order, repeated operations, and constants outside the v25 banks.
        yield (
            f"copy the numbers then add {n} to each then keep numbers above {n} then sum the results",
            [(a, sum(x + n for x in a if x > 0)) for a in arrays],
        )
        yield (
            f"copy the numbers then sort ascending then take the first 3 entries then multiply each by {n} then subtract {n} from each then return the list",
            [(a, [(x - 1) * n for x in sorted(a)[:3]]) for a in arrays],
        )
        yield (
            f"copy the numbers then keep numbers at least -{n} then reverse the order then take the last 2 entries then square each number then sum the results",
            [(a, sum(x * x for x in [y for y in a if y >= -n][:2])) for a in arrays],
        )
    for ch in "bzxqwk":
        arrays = [
            [],
            [" " + ch + " ", "aa", ch + "a", "a" + ch, " ", ch * 2, "_"],
            ["x", "q", "Bz", " Zx "],
        ]
        arrays.extend(
            [
                [
                    "".join(rng.choices(ch + "abc z", k=rng.randrange(11)))
                    for _ in range(10)
                ]
                for _ in range(7)
            ]
        )
        yield (
            f"trim each word then keep strings containing {ch} then reverse each string then sort descending then return the list",
            [
                (a, sorted([s.strip()[::-1] for s in a if ch in s], reverse=True))
                for a in arrays
            ],
        )


def groups():
    old = json.loads((V25 / "results.json").read_text())["large"]["workflows"]
    original = []
    for row in old:
        task = pipelines(row["uid"])
        if row["prompt"] != task[0]:
            raise RuntimeError("Old task mismatch")
        original.append((row["uid"], *task))
    yield "original", original
    ids = random.Random(26002).sample(range(6_200_000, 9_900_000), 128)
    yield "fresh", [(i, *pipelines(i)) for i in ids]
    tests = []
    for i, (q, examples) in enumerate(independent()):
        tests.append(
            (i, q, [f"assert transform({x!r}) == {y!r}" for x, y in examples], None)
        )
    yield "independent", tests
    variants = []
    for i, q, checks, _ in tests:
        alt = (
            q.replace("copy the numbers", "start with the numbers")
            .replace("then sort ascending", "then sort smallest first")
            .replace("then sum the results", "then total the results")
            .replace("trim each word", "strip whitespace from each word")
        )
        variants.append((i, alt, checks, None))
    yield "reworded", variants


def evaluate(weights, out):
    torch.set_num_threads(2)
    net, codec = open_writer(weights)
    lib = preload()
    report = {
        "weights_sha256": hashlib.sha256(
            weights.with_suffix(".npz").read_bytes()
        ).hexdigest()
    }
    for label, tasks in groups():
        # Batch distinct normalized prompts within each evaluation set for speed.
        # No target code or unit test is visible to the decoder.
        batches = [[normalize(part) for part in split(t[1])] for t in tasks]
        predictions = spans(
            net, codec, sorted({q for batch in batches for q, _ in batch})
        )
        rows = []
        for (uid, prompt, checks, reference), steps in zip(tasks, batches, strict=True):
            error = ""
            try:
                code = assemble(steps, predictions)
            except ValueError as exc:
                code = ""
                error = str(exc)
            task = {"test_setup_code": "", "test_list": checks}
            if reference is not None and execute(lib, reference, task) != "pass":
                raise RuntimeError("Invalid reference")
            status = execute(lib, code, task)
            row = {
                "uid": uid,
                "prompt": prompt,
                "code": code,
                "status": status,
                "checks": len(checks),
            }
            if reference is not None:
                row["exact"] = code == reference
            if error:
                row["error"] = error
            rows.append(row)
        summary = {
            "counts": dict(Counter(r["status"] for r in rows)),
            "total": len(rows),
        }
        if label in ("original", "fresh"):
            summary["exact"] = sum(r["exact"] for r in rows)
        print(label, summary, flush=True)
        report[label] = {**summary, "rows": rows}
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=ROOT / "workflow")
    p.add_argument("--out", type=Path, default=ROOT / "results.json")
    a = p.parse_args()
    evaluate(a.weights, a.out)
