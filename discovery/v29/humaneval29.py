"""HumanEval description-only adaptation for the v22 restricted execution judge.

This is a custom evaluation. Do not compare scores to standard prompt completion.
Only send task["text"] to the model. No target code is returned by tasks().
"""

import ast
import gzip
import hashlib
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


def _read(path):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("Unexpected HumanEval archive revision")
    rows = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    if {r["task_id"] for r in rows} != {f"HumanEval/{i}" for i in range(164)} or len(
        rows
    ) != 164:
        raise ValueError("Expected 164 distinct tasks")
    return rows


def _description(row):
    entry = row["entry_point"]
    f = next(
        n
        for n in ast.parse(row["prompt"]).body
        if isinstance(n, ast.FunctionDef) and n.name == entry
    )
    # One task puts an import before its description.
    doc = next(
        n.value.value
        for n in f.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
    )
    doc = inspect.cleandoc(doc)
    marker = re.compile(
        r">>>|\b(?:for\s+)?examples?\b|\be\.g\.|\bfor instance\b"
        r"|^\s*(?:input|output|sample|illustration)\s*:|\b"
        + re.escape(entry)
        + r"\s*\(",
        flags=re.I | re.M,
    )
    text = " ".join(marker.split(doc, 1)[0].strip(' \n\t"').split())
    if not text:
        raise ValueError("Missing description")
    return text


def tasks(path):
    # The judge infers the function name from the first call-like string in
    # tests[0]. An assertion message sets that convention without a dummy call.
    return [
        {
            "text": _description(r),
            "task_id": r["task_id"],
            "test_setup_code": r["test"],
            "test_list": [
                "assert solve is not None, 'expected solve(...)'",
                "check(solve)",
            ],
        }
        for r in _read(path)
    ]


def verify(path):
    """Exercise the original reference programs only through the existing judge."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v22"))
    from benchmark import execute, preload

    lib = preload()
    scores = Counter()
    for row, task in zip(_read(path), tasks(path), strict=True):
        entry = row["entry_point"]
        source = row["prompt"] + row["canonical_solution"]
        # Several prompts define a helper before the function under test.
        if entry != "solve":
            source += f"\n\ndef solve(*args, **kwargs):\n    return {entry}(*args, **kwargs)\n"
        scores[execute(lib, source, task)] += 1
    return dict(scores)


if __name__ == "__main__":
    print(verify(sys.argv[1]))
