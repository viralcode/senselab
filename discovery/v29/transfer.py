"""Crossed design for testing whether a writer composes conditions with actions."""

from itertools import product

SOURCES = [
    ("the first column", "r[0]", lambda r: r[0]),
    ("the last column", "r[-1]", lambda r: r[-1]),
    ("the sum of each row", "sum(r)", sum),
    ("the largest entry of each row", "max(r)", max),
    ("the smallest entry of each row", "min(r)", min),
    ("the length of each row", "len(r)", len),
]
TRANSFORMS = [
    ("keep only positive values", "x > 0", lambda x: x > 0),
    ("exclude zeros", "x != 0", lambda x: x != 0),
    ("keep even numbers", "x % 2 == 0", lambda x: x % 2 == 0),
    ("keep odd numbers", "x % 2 != 0", lambda x: x % 2 != 0),
    ("keep values below five", "x < 5", lambda x: x < 5),
    ("keep values above two", "x > 2", lambda x: x > 2),
]
OUTPUTS = [
    (
        "sort in descending order",
        "sorted(v, reverse=True)",
        lambda v: sorted(v, reverse=True),
    ),
    ("sort in ascending order", "sorted(v)", sorted),
    ("return the squares", "[x * x for x in v]", lambda v: [x * x for x in v]),
    ("count the distinct values", "len(set(v))", lambda v: len(set(v))),
    ("return their sum", "sum(v)", sum),
    ("return them in reverse order", "v[::-1]", lambda v: v[::-1]),
    (
        "return their absolute values",
        "[abs(x) for x in v]",
        lambda v: [abs(x) for x in v],
    ),
]


def grid(test):
    for i, j, k in product(
        range(len(SOURCES)), range(len(TRANSFORMS)), range(len(OUTPUTS))
    ):
        if ((i + 2 * j + 3 * k) % 7 == 2) != test:
            continue
        src, s, fn = SOURCES[i]
        cond, c, ok = TRANSFORMS[j]
        out, o, format_result = OUTPUTS[k]
        code = f"def solve(data):\n    v = [{s} for r in data]\n    v = [x for x in v if {c}]\n    return {o}\n"

        def reference(data, f=fn, p=ok, g=format_result):
            return g([x for x in map(f, data) if p(x)])

        yield (src, cond, out), code, reference


def pairs():
    for (src, cond, out), code, _ in grid(False):
        for q in [
            f"take {src} then {cond} then {out}",
            f"extract {src}, {cond}, {out}",
            f"for a matrix get {src} and {cond} then {out}",
            f"use {src} from the rows, {cond} and {out}",
        ]:
            yield q, code
    for q in [
        "create a while loop",
        "while loop",
        "a counter with a while loop",
        "print zero through n minus one using a while loop",
        "show a while loop in python",
        "count up in a while loop",
    ]:
        yield q, "def solve(n):\n    i = 0\n    while i < n:\n        print(i)\n        i += 1\n"
