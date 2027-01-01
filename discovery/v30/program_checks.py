"""Blind, greedy JS decoding. The offline oracle is never visible to the writer."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
from program_data import rows, shape, mixed

ROOT = Path(__file__).resolve().parent
FINGERPRINTS = {
    14336: "642774a8f29140d0d09597acc5cda20735f7a4cfe3500609e8efdb5885c5fb36",
    4096: "e0dfa5b2917d362667ec6b44320100d1b095e954b3aeca4fcad44c9081e4ce11",
    384: "2754c673c69b3222d96a897f4bfe79856b516aaf5fb4239f9f3cca57f67f60b6",
}


def digest(ds):
    return hashlib.sha256(
        "".join(t["q"] + "\n" + t["code"] for t in ds).encode()
    ).hexdigest()


# Only for trusted checkpoints produced by this training code. This is a
# fail-closed smoke check on the emitted subset, not a sandbox for third-party code.
BUILTINS = dict(sum=sum, len=len, min=min, max=max, sorted=sorted, abs=abs)
ALLOWED = "Module FunctionDef arguments arg Expr Return If IfExp Continue For Assign List Name Load Store Constant ListComp comprehension Compare Eq NotEq In Gt Lt GtE LtE BoolOp And UnaryOp USub Not BinOp Add Sub Mult Mod Pow Call keyword Subscript Attribute".split()


def compile_model(code):
    t = ast.parse(code)
    if (
        len(t.body) != 1
        or not isinstance(t.body[0], ast.FunctionDef)
        or t.body[0].name != "solve"
    ):
        raise ValueError()
    nodes = list(ast.walk(t))
    if (
        len(nodes) > 245
        or sum(isinstance(n, (ast.For, ast.comprehension)) for n in nodes) > 1
    ):
        raise ValueError()
    for n in nodes:
        if type(n).__name__ not in ALLOWED:
            raise ValueError(type(n).__name__)
        if isinstance(n, ast.Name) and n.id not in {
            *BUILTINS,
            "data",
            "k",
            "x",
            "y",
            "best",
        }:
            raise ValueError()
        if isinstance(n, ast.Attribute) and not (
            isinstance(n.value, ast.Name)
            and n.value.id == "best"
            and n.attr in {"append", "index"}
        ):
            raise ValueError()
        if isinstance(n, ast.Call) and not (
            isinstance(n.func, ast.Attribute)
            or isinstance(n.func, ast.Name)
            and n.func.id in BUILTINS
        ):
            raise ValueError()
        if (
            isinstance(n, ast.Constant)
            and n.value is not None
            and (type(n.value) != int or not 0 <= n.value <= 9999)
        ):
            raise ValueError()
        if (
            isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Pow)
            and not (isinstance(n.right, ast.Constant) and n.right.value in (2, 3))
        ):
            raise ValueError()
        if isinstance(n, (ast.For, ast.comprehension)) and not (
            isinstance(n.iter, ast.Name) and n.iter.id == "data"
        ):
            raise ValueError()
    ns = {"__builtins__": BUILTINS}
    exec(compile(t, "<checkpoint>", "exec"), ns)
    return ns["solve"]


def cases(row):
    r = random.Random(191)
    if row["task"] == "arithmetic":
        for x, y in [(0, 0), (1, 2), (2, 1), (1, -1), (-1, 1), (-9, -3)] + [
            (r.randint(-100, 100), r.randint(-100, 100)) for _ in range(24)
        ]:
            yield x, y
    else:
        literals = map(int, re.findall(r"\d+", row["q"]))
        boundary = [x + delta for x in literals for delta in (-1, 0, 1)]
        arrays = [
            [],
            [0],
            [7, 7, 7],
            [-3, -1, -3, -7],
            [0, 7, -2, 1, 1, 7, 2, -3],
            boundary,
            list(range(-105, 106)),
            list(range(105, -106, -1)),
        ] + [r.choices(range(-110, 111), k=3 * i) for i in range(1, 23)]
        for i, a in enumerate(arrays):
            yield (a, [2, 1, 0, 3, -1, 4][i % 6]) if row["code"].startswith(
                "def solve(data, k)"
            ) else (a,)


def passes(row, code):
    try:
        fn = compile_model(code)
        ref = compile_model(row["code"])
        for args in cases(row):
            copy = tuple(x[:] if isinstance(x, list) else x for x in args)
            a, b = fn(*copy), ref(*args)
            if copy != args or type(a) != type(b) or a != b:
                return False
        return True
    except (
        ValueError,
        TypeError,
        IndexError,
        NameError,
        SyntaxError,
        ArithmeticError,
        AttributeError,
    ):
        return False


def probes():
    # Independent English prompts and oracles. These do not require novel ASTs.
    fold = [
        ("Please add up the even numbers", "sum([x for x in data if x%2==0])"),
        ("What's the sum of all negative values?", "sum([x for x in data if x<0])"),
        (
            "Give me the sum of squares for all odds",
            "sum([x**2 for x in data if x%2!=0])",
        ),
        ("How many entries are bigger than 41?", "len([x for x in data if x>41])"),
        ("Keep just the positive integers", "[x for x in data if x>0]"),
        (
            "I need a list of the magnitudes of the negative values",
            "[abs(x) for x in data if x<0]",
        ),
        (
            "Add the cubes of numbers smaller than 57",
            "sum([x**3 for x in data if x<57])",
        ),
        (
            "Square each even element and return the largest result",
            "max([x**2 for x in data if x%2==0],default=None)",
        ),
        (
            "Return all odd numbers less than 48 in ascending order",
            "sorted([x for x in data if x%2!=0 and x<48])",
        ),
        ("Give me all the multiples of 37", "[x for x in data if x%37==0]"),
        ("Filter out zeros then double the rest", "[2*x for x in data if x!=0]"),
        (
            "Count the positive numbers divisible by 31",
            "len([x for x in data if x>0 and x%31==0])",
        ),
    ]
    arithmetic = [
        ("What's twice x plus the cube of y?", "2*x+y**3"),
        ("Subtract the square of y from x", "x-y**2"),
        ("Multiply x by the absolute value of y", "x*abs(y)"),
        ("Which is larger, the cube of x or twice y?", "max(x**3,2*y)"),
        ("Take x plus 64 and multiply that by y", "(x+64)*y"),
        ("Find the distance between x and y", "abs(x-y)"),
        ("Return the smaller of x and y squared", "min(x,y**2)"),
        ("Calculate the sum of x squared and y squared", "x**2+y**2"),
    ]
    out = [
        dict(task=kind, q=q, code="def solve(" + args + "):\n    return " + expr + "\n")
        for kind, args, lst in [
            ("fold", "data", fold),
            ("arithmetic", "x, y", arithmetic),
        ]
        for q, expr in lst
    ]
    for q, k, high, distinct in [
        ("What is the runner up when ties are ignored?", 2, True, True),
        ("Give the third highest value, duplicates count", 3, True, False),
        ("Find the second smallest number ignoring duplicates", 2, False, True),
        ("Pick the fifth lowest number and count repeated values", 5, False, False),
    ]:
        data = "[]"
        body = (
            "    best = []\n    for x in data:\n"
            + ("        if x in best:\n            continue\n" if distinct else "")
            + "        best.append(x)\n"
        )
        out.append(
            dict(
                q=q,
                task="rank",
                code="def solve(data):\n"
                + body
                + f"    return sorted(best)[{(-k if high else k-1)}] if len(best)>={k} else None\n",
            )
        )
    return out


def fresh():
    # Authored separately after freezing the final training generator. No
    # benchmark strings are fed to the training scripts. Deliberately include
    # idioms and phrasing that a controlled grammar does not express.
    tasks = [
        (
            "All I need is the sum of positive values under 43",
            "sum([x for x in data if x>0 and x<43])",
        ),
        (
            "Add together the odd integers over 81",
            "sum([x for x in data if x%2!=0 and x>81])",
        ),
        (
            "Total the cubes of the even values less than 73",
            "sum([x**3 for x in data if x%2==0 and x<73])",
        ),
        (
            "How many of the integers are negative and odd?",
            "len([x for x in data if x<0 and x%2!=0])",
        ),
        ("Only keep entries that are not zero", "[x for x in data if x!=0]"),
        (
            "Please list the squares of the odd values above 35",
            "[x**2 for x in data if x%2!=0 and x>35]",
        ),
        (
            "Get me a count of the even values at most 44",
            "len([x for x in data if x%2==0 and x<=44])",
        ),
        ("Take all negative numbers and square them", "[x**2 for x in data if x<0]"),
        (
            "Include the positive numbers only and return their total",
            "sum([x for x in data if x>0])",
        ),
        ("How many multiples of 59 are there?", "len([x for x in data if x%59==0])"),
        ("Remove anything below 56", "[x for x in data if x>=56]"),
        (
            "What is the minimum of the absolute values of the odd integers?",
            "min([abs(x) for x in data if x%2!=0],default=None)",
        ),
        (
            "Please total all even integers greater than 39",
            "sum([x for x in data if x%2==0 and x>39])",
        ),
        (
            "I want the largest of the squares of the negative numbers",
            "max([x**2 for x in data if x<0],default=None)",
        ),
        (
            "Return a sorted list of every positive even value",
            "sorted([x for x in data if x>0 and x%2==0])",
        ),
        ("Double all integers except zero", "[2*x for x in data if x!=0]"),
        ("Tell me the product of twice y and the magnitude of x", "2*y*abs(x)"),
        ("How far apart are x squared and y cubed?", "abs(x**2-y**3)"),
        ("Take the cube of y away from the square of x", "x**2-y**3"),
        (
            "Give me the larger of the absolute value of y and x cubed",
            "max(abs(y),x**3)",
        ),
        ("What is y squared minus double x?", "y**2-2*x"),
        ("Compute x multiplied by the square of y", "x*y**2"),
        ("Find the absolute value of x minus y", "abs(x-y)"),
        ("Add together the cube of x and the cube of y", "x**3+y**3"),
    ]
    return [
        dict(
            q=q,
            task="fold" if i < 16 else "arithmetic",
            code=("def solve(data):" if i < 16 else "def solve(x, y):")
            + "\n    return "
            + expr
            + "\n",
        )
        for i, (q, expr) in enumerate(tasks)
    ]


def decode(weights, ds):
    raw = json.dumps(dict(weights=weights, prompts=[r["q"] for r in ds]))
    return json.loads(
        subprocess.check_output(
            ["node", str(ROOT / "program_eval.cjs")], input=raw.encode()
        )
    )


def evaluate(ds, preds, keys, train_code):
    stats = Counter()
    families = {}
    examples = []
    for row, p in zip(ds, preds, strict=True):
        code = p.get("code", "")
        try:
            key = shape(code) if code else None
        except SyntaxError:
            key = None
        valid = bool(key)
        ok = valid and passes(row, code)
        new = valid and key not in keys
        exact = code == row["code"]
        if exact and not ok:
            raise AssertionError(row)
        reference = compile_model(row["code"])
        varying = len({repr(reference(*args)) for args in cases(row)}) > 1
        fields = dict(
            total=1,
            parse=int(valid),
            exact=int(exact),
            replay=int(code in train_code),
            new_shape=int(new),
            passed=int(ok),
            passed_new_shape=int(ok and new),
            passed_replay=int(ok and code in train_code),
            varied_oracles=int(varying),
            passed_new_varied=int(ok and new and varying),
        )
        stats.update(fields)
        families.setdefault(row["task"], Counter()).update(fields)
        if not ok and len(examples) < 3:
            examples.append(
                dict(
                    prompt=row["q"],
                    generated=code,
                    error=p.get("reason"),
                    reference=row["code"],
                )
            )
    return dict(stats=stats, by_task=families, failures=examples)


def counterfactual(w, ds):
    # Change both operand bindings while holding every word fixed. Exclude
    # observationally equivalent swaps such as two commutative additions.
    original = []
    swapped = []
    for t in ds:
        digits = re.findall(r"\d+", t["q"])
        if len(digits) < 2:
            continue
        digits[:2] = digits[:2][::-1]
        it = iter(digits)
        s = dict(
            t,
            q=re.sub(r"\d+", lambda m: next(it), t["q"]),
            code=re.sub(r"\$(\d+)", lambda m: digits[int(m[1])], t["target"]),
        )
        if passes(t, s["code"]):
            continue
        original.append(t)
        swapped.append(s)
    a = decode(w, original)
    b = decode(w, swapped)
    return dict(
        pairs=len(a),
        both_exact=sum(
            p.get("code") == x["code"] and q.get("code") == y["code"]
            for x, y, p, q in zip(original, swapped, a, b, strict=True)
        ),
        both_pass=sum(
            passes(x, p.get("code", "")) and passes(y, q.get("code", ""))
            for x, y, p, q in zip(original, swapped, a, b, strict=True)
        ),
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "program.json")
    parser.add_argument("--save", type=Path)
    a = parser.parse_args()
    raw = a.weights.read_bytes()
    w = json.loads(raw)
    train = rows("train", w.get("base", w["count"]), 3120)
    validation = rows("validation", 384, 3122, novel=True)
    assert (
        digest(train) == FINGERPRINTS[len(train)]
        and digest(validation) == FINGERPRINTS[len(validation)]
    )
    if w.get("variation"):
        train = mixed(train, w["variation"])
        assert len(train) == w["count"] and digest(train) == w["train_digest"]
    keys = {r["shape"] for r in train if r["shape"]}
    train_code = {r["code"] for r in train if r["code"]}
    assert len(keys) == w["shapes"]
    groups = {
        "held_out": rows("test", 360, 3241, novel=True),
        "deeper": rows("test", 120, 3242, novel=True, long=True),
        "english": probes(),
    }
    groups["fresh"] = fresh()
    for name in ("held_out", "deeper"):
        shapes = {t["shape"] for t in groups[name]}
        assert not shapes & keys and len(shapes) == len(groups[name])
    assert not {r["q"] for ds in groups.values() for r in ds} & {r["q"] for r in train}
    out = dict(
        checkpoint=hashlib.sha256(raw).hexdigest(),
        train=len(train),
        train_digest=digest(train),
        structures=len(keys),
        distinct_programs=len(train_code),
        cases_per_prompt=30,
    )
    for name, ds in groups.items():
        preds = decode(w, ds)
        out[name] = evaluate(ds, preds, keys, train_code)
        print(name, dict(out[name]["stats"]), flush=True)
        if name == "held_out":
            out["examples"] = [
                dict(prompt=t["q"], code=p["code"])
                for t, p in zip(ds, preds)
                if "code" in p and p["code"] == t["code"]
            ][:3]
            out["binding"] = counterfactual(w, ds)
        if name in ("fresh", "english"):
            out[name]["details"] = [
                dict(
                    prompt=t["q"],
                    generated=p.get("code"),
                    passed=passes(t, p.get("code", "")),
                    replay=bool(p.get("code") in train_code),
                )
                for t, p in zip(ds, preds)
            ]
    if a.save:
        a.save.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
