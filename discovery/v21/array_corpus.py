"""Synthetic prompt/code pairs for training only. The browser never loads this file."""

import re, random, itertools
from pathlib import Path

R = Path(__file__).resolve().parent
SHAPES = [
    [
        "list",
        "array",
        "1d array",
        "one dimensional array",
        "1d list",
        "flat list",
        "vector",
        "list of numbers",
        "sequence",
        "array of integers",
    ],
    [
        "2d array",
        "matrix",
        "2d list",
        "grid",
        "two dimensional array",
        "nested list",
        "array of arrays",
        "table",
        "list of lists",
        "2 dimensional array",
        "2d grid",
        "two dimensional list",
        "2 dimensional list",
    ],
    [
        "3d array",
        "three dimensional array",
        "3d list",
        "3 dimensional list",
        "cube",
        "3d grid",
        "three dimensional list",
        "3 dimensional array",
    ],
]
MODES = {
    "first": [
        "find",
        "search",
        "find first",
        "locate",
        "search for",
        "return the first position of",
        "find the index of",
        "get the coordinates of",
        "find the first occurrence of",
        "locate the first match for",
        "look up",
        "linear search for",
        "return the position of",
        "find the first index of",
        "give the location of",
    ],
    "last": [
        "find the last",
        "return the last location of",
        "locate the last",
        "last match for",
        "get the last position of",
        "search for the last",
        "find the last index of",
    ],
    "all": [
        "return all coordinates of",
        "find all positions of",
        "locate every",
        "find all",
        "search all occurrences of",
        "all matches for",
        "all indices of",
        "find every occurrence of",
        "get all locations of",
        "return all matches for",
    ],
    "count": [
        "count",
        "how many",
        "count matching",
        "count the number of",
        "find the number of",
        "count occurrences of",
        "how many times do we see",
        "count all",
        "count every",
        "calculate the frequency of",
    ],
    "contains": [
        "check for",
        "contains",
        "does it contain",
        "check if there is",
        "return true for",
        "test for",
        "check membership for",
        "is there",
        "check if it contains",
        "check whether it contains",
        "test if it contains",
        "boolean search for",
    ],
    "sum": [
        "sum",
        "add up",
        "sum all",
        "get the sum of",
        "find the sum of",
        "calculate the sum of",
        "total",
        "compute total of",
        "return the sum of",
    ],
    "squares": [
        "sum squares of",
        "sum the squares of",
        "get the sum of squares of",
        "calculate the sum of the squares of",
        "find the sum of squares of",
        "total of squared",
        "sum of squared",
    ],
    "values": [
        "collect",
        "return a list of",
        "keep",
        "filter for",
        "extract",
        "get a list of",
        "gather",
        "list out",
        "retain",
    ],
    "double": [
        "double",
        "return twice",
        "double all",
        "multiply by two the",
        "return a list of doubled",
        "double each",
    ],
}
TESTS = {
    "eq": (
        [
            "a value",
            "target",
            "an element",
            "a number",
            "the target",
            "the query",
            "an item",
            "a matching value",
            "matches",
            "values equal to target",
            "occurrences of target",
            "a specific number",
            "the given number",
        ],
        "x == target",
    ),
    "gt": (
        [
            "values above target",
            "numbers greater than target",
            "elements larger than a limit",
            "numbers above a threshold",
            "values exceeding target",
            "items bigger than the target",
        ],
        "x > target",
    ),
    "lt": (
        [
            "values below target",
            "numbers less than target",
            "values under a limit",
            "elements smaller than a threshold",
            "numbers lower than target",
        ],
        "x < target",
    ),
    "pos": (
        [
            "positive numbers",
            "positives",
            "positive values",
            "positive integers",
            "values that are positive",
            "positive elements",
        ],
        "x > 0",
    ),
    "neg": (
        [
            "negative numbers",
            "negative integers",
            "negatives",
            "negative values",
            "negative elements",
            "values that are negative",
        ],
        "x < 0",
    ),
    "even": (
        [
            "even numbers",
            "evens",
            "even values",
            "even integers",
            "even elements",
            "values that are even",
        ],
        "x % 2 == 0",
    ),
    "odd": (
        [
            "odd numbers",
            "odds",
            "odd values",
            "odd integers",
            "odd elements",
            "values that are odd",
        ],
        "x % 2 != 0",
    ),
    "zero": (
        [
            "zeros",
            "zeroes",
            "zero values",
            "values equal to zero",
            "zero elements",
            "zero",
        ],
        "x == 0",
    ),
    "nonzero": (
        [
            "nonzero values",
            "non zero numbers",
            "nonzero elements",
            "nonzero integers",
            "non zero values",
        ],
        "x != 0",
    ),
    "any": (
        [
            "the numbers",
            "the values",
            "every element",
            "all numbers",
            "all values",
            "everything",
            "the elements",
            "the items",
        ],
        "",
    ),
}
EXCLUDE = {
    (2, "first", "eq"),
    (3, "count", "neg"),
    (2, "squares", "odd"),
    (1, "all", "even"),
    (3, "last", "zero"),
    (2, "values", "lt"),
    (1, "contains", "gt"),
    (2, "sum", "pos"),
    (3, "double", "even"),
}


def source(depth, mode, cond):
    test = TESTS[cond][1]
    name = {
        "first": "search",
        "all": "find_all",
        "last": "find_last",
        "contains": "contains",
        "count": "count",
        "sum": "total",
        "squares": "sum_squares",
        "double": "double",
        "values": "collect",
    }[mode]
    result = ["i", "(i, j)", "(i, j, k)"][depth - 1]
    text = ["def " + name + "(data" + (", target" if "target" in test else "") + "):"]
    initial = {
        "all": "[]",
        "last": "None",
        "sum": "0",
        "squares": "0",
        "values": "[]",
        "count": "0",
        "double": "[]",
    }
    if mode in initial:
        text.append("    result = " + initial[mode])
    space = "    "
    for idx, (seq, entry) in enumerate(
        zip(["data", "row", "line"], ["row", "line", "x"][: depth - 1] + ["x"])
    ):
        text.append(
            space + "for " + "ijk"[idx] + ", " + entry + " in enumerate(" + seq + "):"
        )
        space += "    "
    if test:
        text.append(space + "if " + test + ":")
        space += "    "
    operation = {
        "first": "return " + result,
        "last": "result = " + result,
        "all": "result.append(" + result + ")",
        "count": "result += 1",
        "sum": "result += x",
        "squares": "result += x * x",
        "values": "result.append(x)",
        "contains": "return True",
        "double": "result.append(x * 2)",
    }[mode]
    text += [
        space + operation,
        "    return " + {"first": "None", "contains": "False"}.get(mode, "result"),
    ]
    return "\n".join(text) + "\n"


def features(q):
    s = re.sub(r"\b([123])\s*-?\s*d\b", r"\1d", q.lower())
    words = re.findall("[a-z]+|[0-9]+d?", s)
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def pieces(code):
    out = re.findall(r"\n *|[a-zA-Z_]+|\d+|==|!=|\+=| +|.", code)
    assert "".join(out) == code
    return out


def programs():
    for d, m, c in itertools.product((1, 2, 3), MODES, TESTS):
        if c == "any" and m in ("first", "last", "all", "contains"):
            continue
        yield d, m, c


def prompts(spec, n, rng):
    d, m, c = spec
    for _ in range(n):
        verb = rng.choice(MODES[m])
        noun = rng.choice(TESTS[c][0])
        shape = rng.choice(SHAPES[d - 1])
        if c == "eq" and rng.random() < 0.45:
            noun = ""
        if c == "any" and rng.random() < 0.4:
            noun = ""
        q = rng.choice(
            [
                verb + " " + noun + " in a " + shape,
                verb + " " + noun + " for a " + shape,
                verb + " in a " + shape + " " + noun,
                shape + " " + verb + " " + noun,
                verb + " " + noun + " in the " + shape,
                "given a " + shape + " " + verb + " " + noun,
                verb + " " + noun + " from an " + shape,
            ]
        )
        start = rng.choice(
            [
                "",
                "can you ",
                "please ",
                "create a ",
                "implement ",
                "write a ",
                "python function to ",
                "write python to ",
                "make a function that will ",
                "create code to ",
                "how do i ",
                "i want a ",
                "build a ",
                "give me a ",
            ]
        )
        yield " ".join(
            (
                start
                + q
                + rng.choice(["", " in python", " using python", "", "", " please"])
            ).split()
        )
