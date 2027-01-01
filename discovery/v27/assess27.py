"""Run both writers on matched tasks. Only a prompt enters generation."""

import argparse
import hashlib
import json
from collections import Counter
import torch

from env27 import ROOT, V26
from holdout import probes
from benchmark26 import groups, execute, preload
from writer26 import spans, assemble, normalize, split, open_writer


def evaluate(previous):
    torch.set_num_threads(3)
    net, codec = open_writer(V26 / "workflow")
    if previous:

        def interpret(q):
            return [normalize(x) for x in split(q)]

    else:
        from language import Translator

        interpret = Translator().parse
    lib = preload()
    report = {"writer": hashlib.sha256((V26 / "workflow.npz").read_bytes()).hexdigest()}
    if not previous:
        report["language"] = hashlib.sha256(
            (ROOT / "encoder.json").read_bytes()
        ).hexdigest()
    tests = [("new_english", list(probes()))]
    if not previous:
        tests += list(groups())
    batches = {}
    failures = {}
    for label, tasks in tests:
        for _, q, _, _ in tasks:
            try:
                batches[q] = interpret(q)
            except ValueError as exc:
                failures[q] = str(exc)
    # Identical normalized prompts share a forward pass within this evaluation.
    texts = sorted({text for batch in batches.values() for text, _ in batch})
    print("Distinct instructions", len(texts), flush=True)
    draft = spans(net, codec, texts)
    for label, tasks in tests:
        rows = []
        for uid, prompt, checks, ref in tasks:
            error = failures.get(prompt, "")
            code = ""
            if not error:
                try:
                    code = assemble(batches[prompt], draft)
                except ValueError as exc:
                    error = str(exc)
            task = {"test_setup_code": "", "test_list": checks}
            if ref is not None and execute(lib, ref, task) != "pass":
                raise RuntimeError("Bad reference")
            row = {
                "uid": uid,
                "prompt": prompt,
                "code": code,
                "status": execute(lib, code, task),
                "checks": len(checks),
            }
            if not previous:
                row["instructions"] = batches.get(prompt, [])
            if ref is not None:
                row["exact"] = code == ref
            if error:
                row["error"] = error
            rows.append(row)
        summary = {
            "counts": dict(Counter(r["status"] for r in rows)),
            "total": len(rows),
        }
        if label == "new_english":
            summary["both_pass"] = sum(
                rows[i]["status"] == rows[i + 1]["status"] == "pass"
                for i in range(0, len(rows), 2)
            )
        if label in ("original", "fresh"):
            summary["exact"] = sum(r["exact"] for r in rows)
        print(label, summary, flush=True)
        report[label] = {**summary, "rows": rows}
    (ROOT / ("baseline.json" if previous else "results.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--previous", action="store_true")
    evaluate(p.parse_args().previous)
