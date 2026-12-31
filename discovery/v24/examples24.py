"""Synthetic supervised code, execution-checked corrections, and reusable literal slots."""

import itertools
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEX = r"\n *| ?(?:@[123]@|[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|==|!=|<=|>=|\*\*|//|\+=|-=|[^\s])|\s"
NUMBER = r"(?<![\w.])\d+(?:\.\d+)?(?!\w)"


def lex(s):
    out = re.findall(LEX, s)
    assert "".join(out) == s
    return out


def slots(text):
    numbers = []

    def take(m):
        numbers.append(m[0])
        return "@" + str(len(numbers)) + "@"

    return re.sub(NUMBER, take, text), numbers


def fill(s, numbers):
    return re.sub(r"@([123])@", lambda m: numbers[int(m[1]) - 1], s)


SPECIAL = ["<pad>", "<start>", "<code>", "<end>", "<fix>", "<got>", "<want>", "<file>"]


class Codec:
    def __init__(self, words):
        self.words = words
        self.ids = {k: i for i, k in enumerate(words)}

    @classmethod
    def create(cls, rows, limit=2400):
        from collections import Counter

        count = Counter(w for q, c in rows for s in [q, c] for w in lex(s))
        return cls(
            SPECIAL
            + [f"<byte{i}>" for i in range(256)]
            + [w for w, _ in count.most_common(limit)]
        )

    def encode(self, s):
        ids = []
        for word in lex(s):
            if word in self.ids:
                ids.append(self.ids[word])
            else:
                ids.extend(len(SPECIAL) + b for b in word.encode())
        return ids

    def decode(self, ids):
        buf = bytearray()
        for i in ids:
            if len(SPECIAL) <= i < len(SPECIAL) + 256:
                buf.append(i - len(SPECIAL))
            else:
                buf.extend(self.words[i].encode())
        return buf.decode()

    def row(self, q, code):
        prompt = [1] + self.encode(q) + [2]
        return prompt + self.encode(code) + [3], len(prompt) - 1


OPS = [">", "<", ">=", "<=", "==", "!="]
WORDS = ["above", "below", "at least", "at most", "equal to", "not equal to"]
TERMS = ["x", "x * x", "x ** 3", "abs(x)", "2 * x", "x + 1", "x - 1", "-x"]
NAMES = [
    "values",
    "squares",
    "cubes",
    "absolute values",
    "doubled values",
    "incremented values",
    "decremented values",
    "negated values",
]
WRAPS = ["list", "sum", "count", "max", "min", "sorted"]
HOLD = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 7), (5, 5)}


def function(params, expr):
    return f"def solve({params}):\n    return {expr}\n"


def collection(op, term, wrap, negative, style):
    symbol = OPS[op]
    literal = ("-" if negative else "") + "@1@"
    pred = f"x {symbol} {literal}"
    label = NAMES[term]
    cond = [
        f"values {symbol} {literal}",
        f"numbers {WORDS[op]} {literal}",
        f"x {symbol} {literal}",
    ][style % 3]
    expr = TERMS[term]
    body = f"{expr} for x in values if {pred}"
    if wrap == "list":
        out = "[" + body + "]"
    elif wrap == "count":
        out = f"sum(1 for x in values if {pred})"
    elif wrap in ["max", "min"]:
        out = wrap + "((" + body + "), default=None)"
    else:
        out = wrap + "(" + body + ")"
    phrase = {
        "sum": "sum",
        "list": "return",
        "count": "count",
        "max": "find the maximum of",
        "min": "find the minimum of",
        "sorted": "sort",
    }[wrap]
    if style < 3:
        q = phrase + " " + (cond if term == 0 else label + " of " + cond)
    else:
        steps = [
            "",
            " then square them",
            " then cube them",
            " then take absolute values",
            " then double them",
            " then increment them",
            " then decrement them",
            " then negate them",
        ]
        end = {
            "sum": " then sum them",
            "list": "",
            "count": " then count them",
            "max": " then take the maximum",
            "min": " then take the minimum",
            "sorted": " then sort them",
        }[wrap]
        q = "keep " + cond + steps[term] + end
    return q, function("values", out)


def expressions():
    for a, b in [("a", "b"), ("x", "y"), ("left", "right")]:
        for op in OPS + ["+", "-", "*", "/", "//", "%", "**"]:
            for lhs, rhs in [(a, b), (b, a), (a, "@1@"), (a, "-@1@")]:
                params = a + ", " + b if b in (lhs, rhs) else a
                expr = f"{lhs} {op} {rhs}"
                for pre in [
                    "return ",
                    "write a function that returns ",
                    "calculate ",
                    "check if ",
                    "",
                ]:
                    if pre == "check if " and op not in OPS:
                        continue
                    yield pre + expr, function(params, expr)
    for start, stop, desc in itertools.product(
        ["@1@", "-@1@"], ["@2@", "-@2@"], [False, True]
    ):
        for verb in ["print numbers", "print", "count", "display integers"]:
            for prefix, suffix in [
                ("", " using a while loop"),
                ("use a while loop to ", ""),
                ("create a while loop to ", ""),
                ("", " with a while loop"),
            ]:
                q = f"{prefix}{verb} from {start} to {stop}{suffix} " + (
                    "descending" if desc else "ascending"
                )
                yield (
                    q,
                    f"i = {start}\nwhile i {'>=' if desc else '<='} {stop}:\n    print(i)\n    i {'-=' if desc else '+='} 1\n",
                )


def corrections():
    # Execute only internal, fixed training expressions. No user text is evaluated.
    for op, sign in itertools.product(range(6), [False, True]):
        for alt in range(6):
            if op == alt:
                continue
            for term, wrap in [(0, "list"), (0, "sum"), (1, "list")]:
                if (op, term) in HOLD or (alt, term) in HOLD:
                    continue
                q, target = collection(op, term, wrap, sign, 0)
                wrong = collection(alt, term, wrap, sign, 0)[1]
                values = [-6, -3, -1, 1, 3, 5]

                def run(text, values=values):
                    env = {"__builtins__": {"sum": sum}}
                    exec(fill(text, ["3"]), env)  # noqa: S102 - fixed internal generator only
                    return env["solve"](values)

                want, got = run(target), run(wrong)
                if want != got:
                    yield (
                        q
                        + "\nfailed "
                        + OPS[alt]
                        + " on "
                        + str(values)
                        + " got "
                        + str(got)
                        + " expected "
                        + str(want),
                        target,
                    )


def records():
    rng = random.Random(2401)
    rows = []
    for op, term, wrap, negative in itertools.product(
        range(6), range(8), WRAPS, [False, True]
    ):
        if (op, term) in HOLD or (wrap == "count" and term != 0):
            continue
        for style in range(6):
            q, c = collection(op, term, wrap, negative, style)
            rows.append((q, c))
            if style in [0, 1, 3]:
                rows.append(
                    (
                        rng.choice(
                            [
                                "please ",
                                "write a function to ",
                                "python function to ",
                                "",
                            ]
                        )
                        + q,
                        c,
                    )
                )
    rows += list(expressions()) * 2 + list(corrections()) * 3
    rng.shuffle(rows)
    return rows
