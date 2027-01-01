"""Additional evaluation written after the v27 model weights were frozen."""

import json
from collections import Counter
from env27 import ROOT, V26
from benchmark26 import execute, preload
from writer26 import open_writer, spans, assemble, normalize, split
from language import Translator, clauses
from train27 import dataset
import torch


def cases():
    numbers = [
        [],
        [-5, 7, 3, 11, 3, 7],
        [5, 5, 4, 6, -4, 0],
        [1],
        [3, -1, 3, -7, -3],
        [0, 8, 4, 5, 8],
        list(range(-8, 15)),
    ]
    words = [
        [],
        [" Sky ", "RAIN", " Sea ", " rain "],
        ["", " "],
        ["a b", " aa ", "z", "bee"],
        [" kite ", "blue", "Blue", "x"],
        ["9", "Red", "c.e"],
        [" Yy", "abc", "xyz", " Yy "],
    ]
    tasks = [
        (
            "Use a list of numbers then keep values strictly above 5 then add up what remains",
            lambda a: sum(n for n in a if n > 5),
        ),
        (
            "Take the numbers as input then keep numbers less than 5 then find the sum",
            lambda a: sum(n for n in a if n < 5),
        ),
        (
            "Copy these numbers then increase each one by 31 then show me the result list",
            lambda a: [n + 31 for n in a],
        ),
        (
            "Start with the numeric list then decrease each number by 31 then output the list",
            lambda a: [n - 31 for n in a],
        ),
        (
            "Make a copy of my numbers then put them in ascending order then return the sorted list",
            sorted,
        ),
        (
            "Make a copy of my numbers then put them in descending order then return the sorted list",
            lambda a: sorted(a, reverse=True),
        ),
        (
            "Take a list of input numbers then keep just the first 2 items then sum these values",
            lambda a: sum(a[:2]),
        ),
        (
            "Take a list of input numbers then keep just the last 2 items then sum these values",
            lambda a: sum(a[-2:]),
        ),
        (
            "Use this list of numbers then square each value then give me the total",
            lambda a: sum(n * n for n in a),
        ),
        (
            "Copy the input numbers then keep the unique values in their original order then give me back the list",
            lambda a: list(dict.fromkeys(a)),
        ),
        (
            "Trim spaces from every word then convert them to lowercase then join them with commas",
            lambda a: ",".join(x.strip().lower() for x in a),
        ),
        (
            "Trim spaces from every word then convert them to uppercase then join them with commas",
            lambda a: ",".join(x.strip().upper() for x in a),
        ),
        (
            "Clean up the whitespace around each word then reverse the list order then return those results",
            lambda a: [x.strip() for x in a[::-1]],
        ),
        (
            "Clean up the whitespace around each word then reverse the letters of each word then return those results",
            lambda a: [x.strip()[::-1] for x in a],
        ),
        (
            "Remove whitespace on both sides of each word then keep words containing e then combine them with spaces",
            lambda a: " ".join(x.strip() for x in a if "e" in x),
        ),
        (
            "Strip each word of surrounding spaces then discard strings beginning with b then return all remaining words",
            lambda a: [x.strip() for x in a if not x.strip().startswith("b")],
        ),
    ]
    for i, (q, fn) in enumerate(tasks):
        arr = numbers if i < 10 else words
        yield q, {
            "test_setup_code": "",
            "test_list": [f"assert transform({a!r}) == {fn(a)!r}" for a in arr],
        }


def score():
    torch.set_num_threads(3)
    model, codec = open_writer(V26 / "workflow")
    translator = Translator()
    _, training = dataset()
    lib = preload()
    tests = list(cases())
    parts = {s for q, _ in tests for s, _ in clauses(q)}
    report = {"distinct": len(parts), "overlap": sorted(parts & training.keys())}
    for key in ["v27", "v26"]:
        steps = []
        for q, _ in tests:
            try:
                step = (
                    translator.parse(q)
                    if key == "v27"
                    else [normalize(x) for x in split(q)]
                )
            except ValueError:
                step = []
            steps.append(step)
        predictions = spans(
            model, codec, sorted({s for chain in steps for s, _ in chain})
        )
        rows = []
        for (q, test), chain in zip(tests, steps, strict=True):
            try:
                code = assemble(chain, predictions)
            except ValueError:
                code = ""
            rows.append(
                {
                    "prompt": q,
                    "instructions": chain,
                    "code": code,
                    "outcome": execute(lib, code, test),
                }
            )
        report[key] = {
            "counts": dict(Counter(r["outcome"] for r in rows)),
            "rows": rows,
        }
        print(key, report[key]["counts"], flush=True)
    (ROOT / "blind.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    score()
