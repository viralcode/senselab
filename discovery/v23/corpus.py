"""Generate prompt/code pairs from independent operations and predicates."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V22 = ROOT.parent / "v22"
sys.path.insert(0, str(V22))
import shared

V21 = shared.PREVIOUS


def reductions():
    filters = [
        ("", "numbers|elements|values|items|integers"),
        ("x % 2 == 0", "even numbers|even elements|even integers|evens"),
        ("x % 2 != 0", "odd numbers|odd elements|odd integers|odds"),
        ("x > 0", "positive numbers|positive integers|positive values"),
        ("x < 0", "negative numbers|negative integers|negative values"),
        ("x == 0", "zeroes|zeros|zero values"),
        ("x != 0", "nonzero values|non zero numbers"),
        ("x >= 0", "nonnegative numbers|non negative values"),
        ("x > limit", "values greater than a given number|numbers above a threshold"),
        ("x < limit", "values smaller than a given number|numbers below a threshold"),
        (
            "x % limit == 0",
            "numbers divisible by a given number|multiples of an integer",
        ),
        ("x == limit", "occurrences of a given element|items equal to a given value"),
        ("isinstance(x, int)", "integers in a mixed list|integer elements"),
        ("isinstance(x, str)", "strings|elements of type string"),
        ("x is not None", "non null items|elements excluding None"),
        ("x % 3 == 0", "multiples of three|elements divisible by 3"),
        ("x % 5 == 0", "multiples of five|elements divisible by 5"),
    ]
    ops = [
        ("sum(v)", "sum of|sum|total of"),
        ("len(v)", "number of|count|count of|how many"),
        ("v", "extract|filter for|collect|get all|select"),
        ("[x * x for x in v]", "squares of|square each of the"),
        ("[x ** 3 for x in v]", "cubes of|cube each of the"),
        ("sum(x * x for x in v)", "sum of squares of|sum the squares of"),
        ("sum(x ** 3 for x in v)", "sum of cubes of|sum the cubes of"),
        ("sum(v) / len(v) if v else None", "average of|mean of|average"),
        ("max(v) if v else None", "largest of the|maximum of|greatest of all"),
        ("min(v) if v else None", "smallest of the|minimum of|least of all"),
        ("sorted(v)", "sort the|ascending order of|sort in increasing order the"),
        ("sorted(v, reverse=True)", "descending order of|sort in decreasing order the"),
        ("list(dict.fromkeys(v))", "distinct|unique|remove repeated"),
        ("len(set(v))", "count unique|number of distinct"),
        ("[abs(x) for x in v]", "absolute values of|absolute value of each of the"),
        ("[2 * x for x in v]", "double the|twice each of the"),
        ("v[0] if v else None", "first of the|first matching element among"),
        ("v[-1] if v else None", "last of the|last matching element among"),
    ]
    for idx, (test, names) in enumerate(filters):
        params = "values, limit" if "limit" in test else "values"
        v = "list(values)" if not test else "[x for x in values if " + test + "]"
        for j, (expression, op) in enumerate(ops):
            if idx in (13, 14) and j not in (1, 2, 10, 11, 12, 13, 16, 17):
                continue
            if (idx, j) in [
                (1, 6),
                (2, 5),
                (3, 4),
                (4, 3),
                (8, 7),
                (9, 5),
                (10, 3),
                (7, 15),
            ]:
                continue
            yield (
                [o + " " + n for n in names.split("|") for o in op.split("|")],
                params,
                "v = " + v + "\nreturn " + expression,
            )
        if test:
            for expr, phrase in [
                (
                    "[i for i, x in enumerate(values) if " + test + "]",
                    "indices of|positions of",
                ),
                ("[x for x in values if not (" + test + ")]", "remove|exclude|discard"),
                (
                    "any(" + test + " for x in values)",
                    "check if there are any|test whether there are",
                ),
                (
                    "all(" + test + " for x in values)",
                    "check if all elements are|verify all values are",
                ),
            ]:
                yield (
                    [o + " " + n for n in names.split("|") for o in phrase.split("|")],
                    params,
                    "return " + expr,
                )


def writer_pairs(source, repeats, seed, collection=False):
    rng = random.Random(seed)
    for aliases, params, body in source():
        code = "def solve(" + params + "):\n    " + body.replace("\n", "\n    ") + "\n"
        compile(code, "exercise", "exec")
        for i in range(repeats):
            pre = rng.choice(
                [
                    "",
                    "write a function to ",
                    "write a python function to ",
                    "how to ",
                    "create a function to ",
                    "give me code to ",
                    "can you ",
                    "implement ",
                    "python program to ",
                    "please ",
                    "write a function that will ",
                ]
            )
            verb = (
                rng.choice(
                    [
                        "",
                        "find ",
                        "calculate ",
                        "return ",
                        "get ",
                        "compute ",
                        "find the ",
                        "",
                        "",
                    ]
                )
                if collection
                else ""
            )
            noun = (
                rng.choice(
                    [
                        " in a given list",
                        " in a list",
                        " in the input array",
                        " from a list of integers",
                        " in an array",
                        " of a tuple",
                        " from the given list",
                        "",
                        "",
                    ]
                )
                if collection
                else rng.choice(["", " using python", " in python", "", ""])
            )
            yield pre + verb + aliases[i % len(aliases)] + noun, code


def collections_pairs():
    return writer_pairs(reductions, 26, 2301, True)


def train(name, source, epochs, width, channels, lr=0.004):
    sys.path.insert(0, str(V21))
    from train import fit

    fit(
        name,
        source(),
        epochs,
        width,
        channels,
        20,
        8,
        24,
        threads=4,
        lr=lr,
        output_dir=ROOT,
    )


if __name__ == "__main__":
    train("reduce", collections_pairs, 21, 160, 128, 0.005)
