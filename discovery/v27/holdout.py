"""Unseen multi-step English instructions with executable, independent checks.

Keep this file out of training. Labels are used only for the split audit.
"""

import random


def probes():
    rng = random.Random(27777)
    numbers = [
        [],
        [5],
        [4, 5, 6, 5, -6, 10, 0, 2, -3],
        [0, -8, -5, 5, 7, 3, 8, -12],
        [-10, 4, 5],
    ]
    numbers += [[5] + [rng.randint(-40, 41) for _ in range(11)] for _ in range(5)]
    words = [
        [],
        [" fox ", " x ", "Ax", "a", "aX", " fox "],
        ["  gray ", "z", "abc", "xX"],
        ["", "x", "Z x", "  a b", "x  "],
    ]
    words += [
        [
            " " + "".join(rng.choices("baxbZe", k=rng.randrange(1, 7))) + " "
            for _ in range(9)
        ]
        for _ in range(6)
    ]
    # The 12 pairs exercise differences that change which outputs are valid.
    cases = [
        (
            "Begin with a list of numbers",
            "retain the numbers above 5",
            "return their sum",
            lambda x: sum(n for n in x if n > 5),
        ),
        (
            "Begin with a list of numbers",
            "retain the numbers below 5",
            "return their sum",
            lambda x: sum(n for n in x if n < 5),
        ),
        (
            "Use my numbers",
            "keep only the values at least 5",
            "give me the resulting list",
            lambda x: [n for n in x if n >= 5],
        ),
        (
            "Use my numbers",
            "keep only the values at most 5",
            "give me the resulting list",
            lambda x: [n for n in x if n <= 5],
        ),
        (
            "Take the input numbers",
            "arrange the numbers in ascending order",
            "return only the list",
            sorted,
        ),
        (
            "Take the input numbers",
            "arrange the numbers in descending order",
            "return only the list",
            lambda x: sorted(x, reverse=True),
        ),
        (
            "Start with my numbers",
            "retain the first 3 items",
            "calculate their sum",
            lambda x: sum(x[:3]),
        ),
        (
            "Start with my numbers",
            "retain the last 3 items",
            "calculate their sum",
            lambda x: sum(x[-3:]),
        ),
        (
            "Make a copy of the numbers",
            "add 17 to every number",
            "give back the list",
            lambda x: [n + 17 for n in x],
        ),
        (
            "Make a copy of the numbers",
            "subtract 17 from every number",
            "give back the list",
            lambda x: [n - 17 for n in x],
        ),
        (
            "Take a copy of the numbers",
            "move everything left by one",
            "return the new list",
            lambda x: x[1:] + x[:1],
        ),
        (
            "Take a copy of the numbers",
            "move everything right by one",
            "return the new list",
            lambda x: x[-1:] + x[:-1],
        ),
        (
            "Begin with the input numbers",
            "square all the values",
            "show the first entry or none",
            lambda x: x[0] ** 2 if x else None,
        ),
        (
            "Begin with the input numbers",
            "square all the values",
            "show the last entry or none",
            lambda x: x[-1] ** 2 if x else None,
        ),
        (
            "Use the supplied numbers",
            "get rid of repeated values",
            "show the final list",
            lambda x: list(dict.fromkeys(x)),
        ),
        (
            "Use the supplied numbers",
            "get rid of repeated values",
            "show the running totals",
            lambda x: [
                sum(list(dict.fromkeys(x))[: i + 1]) for i in range(len(set(x)))
            ],
        ),
        (
            "Trim whitespace from every word",
            "turn each word into uppercase",
            "join them using spaces",
            lambda x: " ".join(s.strip().upper() for s in x),
        ),
        (
            "Trim whitespace from every word",
            "turn each word into lowercase",
            "join them using spaces",
            lambda x: " ".join(s.strip().lower() for s in x),
        ),
        (
            "Strip spaces off each word",
            "retain strings containing x",
            "concatenate using commas",
            lambda x: ",".join(s.strip() for s in x if "x" in s),
        ),
        (
            "Strip spaces off each word",
            "retain strings containing x",
            "concatenate using spaces",
            lambda x: " ".join(s.strip() for s in x if "x" in s),
        ),
        (
            "Remove surrounding spaces from each word",
            "keep only strings longer than 3",
            "give me the list back",
            lambda x: [s.strip() for s in x if len(s.strip()) > 3],
        ),
        (
            "Remove surrounding spaces from each word",
            "keep only strings shorter than 3",
            "give me the list back",
            lambda x: [s.strip() for s in x if len(s.strip()) < 3],
        ),
        (
            "Start by trimming each word",
            "reverse every word",
            "give the results back",
            lambda x: [s.strip()[::-1] for s in x],
        ),
        (
            "Start by trimming each word",
            "reverse the entire list",
            "give the results back",
            lambda x: [s.strip() for s in reversed(x)],
        ),
    ]
    for i, (*phrases, fn) in enumerate(cases):
        arrays = words if i >= 16 else numbers
        yield i, " then ".join(phrases), [
            f"assert transform({x!r}) == {fn(x)!r}" for x in arrays
        ], None
