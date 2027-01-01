"""Check emitted Python independently of the JS interpreter on unseen inputs."""

import json, subprocess, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v22"))
from benchmark import preload, execute


def evaluate(wide, active=False, complete=False):
    active = active or complete
    lib = preload()
    entries = subprocess.check_output(
        ["node", "active.cjs" if active else "evaluate.cjs"]
        + (["--wide"] if wide else ["--exact"] if complete else []),
        cwd=ROOT,
        text=True,
    ).splitlines()
    assert len(entries) == 160
    counts = {}
    report = []
    for line in entries:
        item = json.loads(line)
        for k, r in item["cases"].items():
            totals = counts.setdefault(k, Counter())
            tests = [
                f"assert solve({x})=={y}"
                for x, y in item["pairs"]
                + list(zip(item["xs"], item["ys"], strict=True))
            ]
            outcome = execute(
                lib, r.pop("code"), dict(test_list=tests, test_setup_code="")
            )
            r["outcome"] = outcome
            totals[outcome] += 1
            totals["counterexamples"] += r["repairs"]
            totals["expansions"] += r["total"]
            totals["passed_after_repair"] += int(r["repairs"] > 0 and outcome == "pass")
        report.append([item["a"], item["cases"]] + ([item["ask"]] if active else []))
    print(counts)
    (
        ROOT
        / (
            "exact.json"
            if complete
            else (
                "active.json"
                if active
                else "wide.json" if wide else "search-results.json"
            )
        )
    ).write_text(
        json.dumps(dict(summary=counts, results=report), separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    evaluate("--wide" in sys.argv, "--active" in sys.argv, "--exact" in sys.argv)
