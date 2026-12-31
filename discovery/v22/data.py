"""Training-only corpus builders. The exported app loads no program library."""

from pathlib import Path
import re, itertools, random, json, sys

R = Path(__file__).resolve().parent
import array_corpus as arrays


def features(q):
    q = re.sub(r"\b([123])\s*-?\s*d\b", r"\1d", q.lower())
    ns = []

    def num(m):
        ns.append(int(m[0]))
        return " num" + str(len(ns)) + " "

    q = re.sub(r"\b[0-9]+\b", num, q)
    words = re.findall(r"num[0-9]+|[a-z]+|[0-9]+d?", q)
    if len(ns) >= 2:
        words.append("descendingbounds" if ns[0] > ns[1] else "ascendingbounds")
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def pieces(code):
    out = re.findall(
        r"@N[123]@|\n *|[a-zA-Z_]\w*|\d+|==|!=|\*\*|//|>=|<=|\+=|-=|\*=| +|.", code
    )
    assert "".join(out) == code
    return out


def fill(code, prompt):
    nums = re.findall(r"\b[0-9]+\b", prompt)
    return re.sub("@N([123])@", lambda m: str(int(nums[int(m[1]) - 1])), code)


actions = {
    "print": [
        "print",
        "display",
        "show",
        "output",
        "list",
        "iterate through",
        "print out",
        "count",
        "count up",
        "print every",
        "write out",
        "print the numbers",
        "print numbers",
    ],
    "square": [
        "print squares of",
        "show squares of",
        "print the square of",
        "display the squares of",
        "print squared",
        "print the squares of",
        "output squares of",
    ],
    "cube": [
        "print cubes of",
        "display the cube of",
        "print the cubes of",
        "print cubed",
        "show cubes of",
    ],
    "sum": [
        "sum",
        "add up",
        "print the sum of",
        "compute the sum of",
        "add",
        "find the total of",
        "calculate the sum of",
        "sum up",
    ],
    "squares": [
        "sum the squares of",
        "sum squares of",
        "add up the squares of",
        "calculate the sum of squares of",
    ],
    "product": [
        "multiply",
        "get the product of",
        "print product of",
        "calculate the product of",
        "multiply together",
    ],
    "collect": [
        "collect",
        "build a list of",
        "save a list of",
        "append to a list",
        "store in a list",
        "create a list of",
    ],
}
filters = {
    "all": ["numbers", "integers", "the numbers", "values", "all numbers", ""],
    "even": [
        "even numbers",
        "evens",
        "even integers",
        "even values",
        "multiples of two",
    ],
    "odd": ["odd numbers", "odds", "odd integers", "odd values"],
}


# depth of instruction is independent of literal magnitudes
def loop_code(kind, op, cond, direction, bounds):
    desc = direction == "down"
    if bounds == 0:
        start, end = ("5", "1") if desc else ("1", "5")
    elif bounds == 1:
        start, end = ("@N1@", "1") if desc else ("1", "@N1@")
    else:
        start, end = "@N1@", "@N2@"
    lines = []
    init = {"sum": "0", "squares": "0", "collect": "[]", "product": "1"}
    if op in init:
        lines.append("result = " + init[op])
    if kind == "while":
        lines += [
            "i = " + start,
            "while i " + (">=" if desc else "<=") + " " + end + ":",
        ]
    else:
        lines += [
            "for i in range("
            + start
            + ", "
            + end
            + (" - 1, -1" if desc else " + 1")
            + "):"
        ]
    if cond != "all":
        lines.append("    if i % 2 " + ("==" if cond == "even" else "!=") + " 0:")
    body = {
        "print": "print(i)",
        "sum": "result += i",
        "squares": "result += i * i",
        "square": "print(i * i)",
        "cube": "print(i ** 3)",
        "product": "result *= i",
        "collect": "result.append(i)",
    }[op]
    lines.append(("    " if cond == "all" else "        ") + body)
    if kind == "while":
        lines.append("    i " + ("-=" if desc else "+=") + " 1")
    if op in init:
        lines += ["print(result)"]
    return "\n".join(lines) + "\n"


HOLD = {
    ("while", "square", "odd", "up", 2),
    ("for", "sum", "even", "down", 2),
    ("while", "collect", "even", "up", 1),
    ("for", "cube", "all", "up", 2),
    ("while", "sum", "odd", "down", 2),
    ("for", "product", "odd", "up", 2),
}


def loop_examples():
    rng = random.Random(212)
    for spec in itertools.product(
        ("while", "for"), actions, filters, ["up", "down"], range(3)
    ):
        if spec in HOLD:
            continue
        kind, op, cond, way, n = spec
        code = loop_code(*spec)
        for j in range(52):
            intro = rng.choice(
                [
                    "write a",
                    "create a",
                    "give me a",
                    "make a",
                    "show a",
                    "build a",
                    "generate a",
                    "please write a",
                    "implement a",
                    "example of a",
                    "i need a",
                    "can you do a",
                    "",
                ]
            )
            style = kind + rng.choice(
                [
                    " loop",
                    " loop in python",
                    " loop example",
                    " statement",
                    " loop",
                    " loop",
                    " loop",
                ]
            )
            verb = rng.choice(actions[op])
            filt = rng.choice(filters[cond])
            a, b = sorted(rng.sample(range(0, 52), 2))
            if way == "down":
                a, b = b, a
            if n == 0:
                bounds = (
                    rng.choice(
                        [
                            "down",
                            "in reverse",
                            "backwards",
                            "in descending order",
                            "counting down",
                        ]
                    )
                    if way == "down"
                    else ""
                )
            elif n == 1:
                bounds = (
                    (
                        rng.choice(
                            ["down from ", "backwards from ", "in reverse starting at "]
                        )
                        + str(a)
                    )
                    if way == "down"
                    else rng.choice(["to ", "up to ", "through ", "till ", "until "])
                    + str(b)
                )
            else:
                bounds = (
                    rng.choice(["from ", "starting at ", "between ", ""])
                    + str(a)
                    + rng.choice(
                        [" to ", " through ", " and ", " till ", " up to "]
                        if way == "up"
                        else [" to ", " down to ", " through "]
                    )
                    + str(b)
                )
            body = verb + " " + filt + " " + bounds
            if op == "print" and cond == "all":
                if j % 2 == 0:
                    body = bounds
                if not n and way == "up":
                    body = rng.choice(
                        [
                            "",
                            "",
                            "",
                            "",
                            "counting",
                            "print numbers",
                            "print each number",
                            "simple",
                            "example",
                            "",
                        ]
                    )
                if way == "down" and n == 1 and j % 2:
                    body = rng.choice(
                        [
                            "count down from ",
                            "countdown from ",
                            "launch a countdown from ",
                        ]
                    ) + str(a)
            prompt = rng.choice(
                [
                    intro + " " + style + " to " + body,
                    body + " with a " + style,
                    body + " using " + style,
                    intro + " " + style + " " + body,
                    intro + " " + kind + " loop that " + body,
                    "use a " + style + " to " + body,
                ]
            )
            if op == "print" and cond == "all" and n == 0 and way == "up" and j % 2:
                prompt = intro + " " + style
            yield " ".join(prompt.split()), code


def array_examples():
    rng = random.Random(194)
    for spec in arrays.programs():
        for q in arrays.prompts(spec, 22, rng):
            yield q, arrays.source(*spec)
