"""Paired training data for short ordered transformations. No runtime compiler."""

from data import *

STEPS = {
    "evens": (
        "[x for x in result if x % 2 == 0]",
        [
            "keep even numbers",
            "select evens",
            "filter for even values",
            "keep evens",
            "filter even numbers",
        ],
    ),
    "odds": (
        "[x for x in result if x % 2 != 0]",
        [
            "keep odd numbers",
            "select odds",
            "keep odds",
            "filter odd numbers",
            "filter for odd values",
        ],
    ),
    "pos": (
        "[x for x in result if x > 0]",
        [
            "keep positives",
            "select positive values",
            "filter positive numbers",
            "keep positive numbers",
        ],
    ),
    "neg": (
        "[x for x in result if x < 0]",
        [
            "keep negatives",
            "filter negative numbers",
            "select negative values",
            "keep negative numbers",
        ],
    ),
    "double": (
        "[x * 2 for x in result]",
        [
            "double the numbers",
            "double them",
            "double each value",
            "double",
            "multiply each by two",
        ],
    ),
    "square": (
        "[x * x for x in result]",
        [
            "square the numbers",
            "square them",
            "square each value",
            "square",
            "calculate squares",
        ],
    ),
    "abs": (
        "[abs(x) for x in result]",
        [
            "absolute values",
            "take absolute values",
            "get absolute values",
            "make them absolute",
        ],
    ),
    "nonzero": (
        "[x for x in result if x != 0]",
        ["drop zeros", "remove zeros", "keep nonzero numbers", "remove zeroes"],
    ),
    "dedup": (
        "list(dict.fromkeys(result))",
        [
            "keep unique values",
            "remove duplicates",
            "deduplicate",
            "drop duplicates",
            "remove repeated entries",
        ],
    ),
    "sort": (
        "sorted(result)",
        ["sort", "sort ascending", "order smallest to largest", "sort them"],
    ),
    "desc": (
        "sorted(result, reverse=True)",
        [
            "sort descending",
            "sort in descending order",
            "order largest to smallest",
            "sort from high to low",
        ],
    ),
    "reverse": ("result[::-1]", ["reverse", "reverse the order", "reverse them"]),
    "lower": (
        "result.lower()",
        ["lowercase", "convert to lowercase", "make lowercase", "use lowercase"],
    ),
    "upper": (
        "result.upper()",
        ["uppercase", "convert to uppercase", "make uppercase", "use upper case"],
    ),
    "trim": (
        "result.strip()",
        ["trim", "strip whitespace", "trim the text", "remove outer spaces"],
    ),
    "spaces": (
        'result.replace(" ", "")',
        ["remove spaces", "drop spaces", "delete spaces"],
    ),
    "punct": (
        '"" .join(c for c in result if c.isalnum() or c.isspace())'.replace(
            '"" .', '"".'
        ),
        ["remove punctuation", "strip punctuation", "delete punctuation"],
    ),
    "letters": (
        '"" .join(c for c in result if c.isalpha())'.replace('"" .', '"".'),
        ["keep letters", "keep only letters", "remove non letters"],
    ),
    "digits": (
        '"" .join(c for c in result if c.isdigit())'.replace('"" .', '"".'),
        ["extract digits", "keep only digits", "keep digits"],
    ),
}
END = {
    "sum": (
        "sum(result)",
        [
            "sum them",
            "sum",
            "add them up",
            "compute the sum",
            "get the total",
            "return the sum",
        ],
    ),
    "length": (
        "len(result)",
        [
            "count them",
            "count",
            "get the length",
            "return the count",
            "count how many remain",
        ],
    ),
    "none": ("result", [""]),
    "max": (
        "max(result, default=None)",
        ["get the maximum", "return max", "find the largest"],
    ),
    "min": (
        "min(result, default=None)",
        ["return min", "find the smallest", "get the minimum"],
    ),
    "mean": (
        "sum(result) / len(result) if result else None",
        ["compute the average", "find mean", "get the average", "return the mean"],
    ),
    "words": (
        "result.split()",
        ["split into words", "split on spaces", "return words"],
    ),
    "wordcount": (
        "len(result.split())",
        ["count words", "get word count", "count the words"],
    ),
}


def specs():
    for pairs, endings in [
        (list(STEPS)[:12], ["none", "length", "sum", "min", "max", "mean"]),
        (list(STEPS)[11:], ["none", "length", "words", "wordcount"]),
    ]:
        for a, b in itertools.permutations(pairs, 2):
            if {a, b} in [
                {"sort", "desc"},
                {"odds", "evens"},
                {"pos", "neg"},
                {"upper", "lower"},
                {"digits", "letters"},
            ]:
                continue
            for c in endings:
                yield a, b, c


HELD = [
    ("evens", "square", "sum"),
    ("dedup", "desc", "none"),
    ("lower", "punct", "wordcount"),
    ("pos", "double", "mean"),
    ("trim", "upper", "words"),
    ("odds", "double", "length"),
]


def chain_source(spec):
    a, b, c = spec
    return (
        "def transform(result):\n    result = "
        + STEPS[a][0]
        + "\n    result = "
        + STEPS[b][0]
        + "\n    return "
        + END[c][0]
        + "\n"
    )


def chain_pairs():
    rng = random.Random(2111)
    for spec in specs():
        if spec in HELD:
            continue
        a, b, c = spec
        for _ in range(26):
            pre = rng.choice(
                [
                    "",
                    "please ",
                    "write a function to ",
                    "create code to ",
                    "write python to ",
                    "take a list and ",
                    "i need to ",
                    "can you ",
                    "",
                ]
            )
            if "list" in pre and (a in list(STEPS)[12:] or b in list(STEPS)[12:]):
                pre = "take a string and "
            terms = [rng.choice(STEPS[a][1]), rng.choice(STEPS[b][1])]
            if c != "none":
                terms.append(rng.choice(END[c][1]))
            q = pre + rng.choice(
                [" then ", " and then ", ", then ", " and ", " then "]
            ).join(terms)
            yield q, chain_source(spec)


if __name__ == "__main__":
    from train import fit

    fit("chains", chain_pairs(), 13, 144, 96, 16, 8, 24, threads=4)
