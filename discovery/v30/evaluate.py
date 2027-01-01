"""Paired first-draft check using deterministic, bounded integer-list exercises."""
import ast
import builtins
import json
import random
import subprocess
from build import ROOT, load

STEPS = [
    ("keep positive numbers", lambda a: [x for x in a if x > 0]),
    ("remove zeros from list", lambda a: [x for x in a if x]),
    ("reverse a list", lambda a: a[::-1]),
    ("remove duplicate values", lambda a: list(dict.fromkeys(a))),
    ("sort numbers ascending", sorted),
    ("sort numbers in descending order", lambda a: sorted(a, reverse=True)),
    ("double each number", lambda a: [2 * x for x in a]),
    ("square each number", lambda a: [x * x for x in a]),
    ("take absolute values", lambda a: list(map(abs, a))),
    ("keep the first three elements", lambda a: a[:3]),
    ("remove negative numbers", lambda a: [x for x in a if x >= 0]),
    ("multiply each value by 3", lambda a: [x * 3 for x in a]),
]
ENDS = [
    ("sum the list", sum),
    ("count distinct elements", lambda a: len(set(a))),
    ("find the minimum", lambda a: min(a, default=None)),
    ("get the largest number", lambda a: max(a, default=None)),
    ("count even numbers", lambda a: sum(x % 2 == 0 for x in a)),
    ("reverse the list", lambda a: a[::-1]),
]
INPUTS = [
    [],
    [0],
    [-2, 0, 3, 4, -2, 1, 3],
    [4, 3, 1, 5, 2],
    [-5, -1, -1],
    [2, 2, 2, 0, -1],
]


def tasks(seed=3007, exclude=()):
    rng = random.Random(seed)
    seen = set(exclude)
    for length in (1, 2, 3, 4):
        for _ in range(24):
            while True:
                ops = rng.sample(STEPS, length) + [rng.choice(ENDS)]
                prompt = " then ".join(s for s, _ in ops)
                if prompt not in seen:
                    break
            seen.add(prompt)
            answers = []
            for a in INPUTS:
                value = a[:]
                for _, fn in ops:
                    value = fn(value)
                answers.append(value)
            yield prompt, answers


def check(code, expected):
    # Only accept the simple expression subset used by these local exercises.
    if not code:
        return "abstained"
    try:
        tree = ast.parse(code)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return "unsupported"
        allowed = "abs all any bool dict enumerate int len list max min reversed set sorted sum tuple zip".split()
        env = {"__builtins__": {k: getattr(builtins, k) for k in allowed}}
        for n in ast.walk(tree):
            if isinstance(
                n,
                (
                    ast.While,
                    ast.For,
                    ast.Import,
                    ast.ImportFrom,
                    ast.Pow,
                    ast.ClassDef,
                    ast.Lambda,
                    ast.With,
                    ast.Try,
                    ast.AsyncFor,
                ),
            ):
                return "unsupported"
            if isinstance(n, ast.Attribute) and n.attr not in (
                "fromkeys",
                "count",
                "index",
            ):
                return "unsupported"
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id not in allowed
            ):
                return "unsupported"
            if isinstance(n, ast.Name) and n.id.startswith("__"):
                return "unsupported"
        exec(compile(tree, "draft", "exec"), env)
        for x, y in zip(INPUTS, expected, strict=True):
            got = env["solve"](x[:])
            if type(got) is not type(y) or got != y:
                return "wrong"
        return "pass"
    except Exception as exc:
        return type(exc).__name__


def evaluate(suite, filename):
    data = json.dumps(dict(meta=load(), prompts=list(suite))).encode()
    rows = json.loads(
        subprocess.check_output(["node", str(ROOT / "compare.cjs")], input=data)
    )
    assert list(suite) == [row["q"] for row in rows]
    for row in rows:
        for key in ("before", "after", "taught"):
            row[key] = check(row[key], suite[row["q"]])
    summary = {
        key: sum(r[key] == "pass" for r in rows)
        for key in ["before", "after", "taught"]
    }
    summary["regressions"] = sum(
        r["before"] == "pass" and r["after"] != "pass" for r in rows
    )
    summary["total"] = len(rows)
    print(summary)
    (ROOT / filename).write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    dev = dict(tasks())
    evaluate(dev, "workflows.json")
    transfer = dict(tasks(73103, dev))
    assert not set(dev).intersection(transfer)
    evaluate(transfer, "transfer.json")
