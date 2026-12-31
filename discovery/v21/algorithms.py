"""Recover selected training functions from the pinned MIT-licensed archive."""

import zipfile, ast, re, json, random, builtins
from pathlib import Path
from data import R, pieces

commit = "9059f70e80e3be3c987b9e7c20d63f5053b0d440"


def rebuild():
    from urllib.request import urlopen

    local = R.parent / "work/v18/Python.zip"
    if not local.is_file():
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(
            urlopen(
                "https://codeload.github.com/TheAlgorithms/Python/zip/" + commit
            ).read()
        )
    z = zipfile.ZipFile(local)
    prefix = z.namelist()[0]
    assert z.comment.decode() == commit
    (R / "TheAlgorithms-MIT.txt").write_text(
        z.read(prefix + "LICENSE.md").decode().strip() + "\n"
    )
    allowed = set(json.loads((R / "algorithms.json").read_text()))
    selected = {}
    root = "https://github.com/TheAlgorithms/Python/blob/" + commit + "/"
    for n in sorted(z.namelist()):
        path = n[len(prefix) :]
        if path.split("/")[0] not in (
            "conversions",
            "dynamic_programming",
            "backtracking",
            "sorts",
            "maths",
            "graphs",
            "matrix",
            "strings",
            "geometry",
            "searches",
            "data_structures",
            "divide_and_conquer",
            "greedy_methods",
            "boolean_algebra",
        ):
            continue
        if not n.endswith(".py") or re.search(
            "factoriz|primality|prime|encrypt|cipher|crypt|key_exchange|modular|discrete_log|factorisation|factorization|hash|euclid|elliptic|password|rsa|pell|shor_algorithm",
            path,
            re.I,
        ):
            continue
        try:
            t = ast.parse(z.read(n))
        except SyntaxError:
            continue
        for f in t.body:
            if (
                not isinstance(f, ast.FunctionDef)
                or f.name.startswith("_")
                or len(f.name) < 4
                or f.name in selected
                or f.decorator_list
            ):
                continue
            if f.name not in allowed:
                continue
            title = f.name.replace("_", " ")
            if re.search(
                r"^(binary search|bubble sort|quick sort|merge sort|insertion sort|selection sort|factorial|fibonacci|fizz buzz|gcd|lcm|palindrome|is palindrome|binary search by recursion|mean|median|reverse|is leap year|sum of digits|is even|is odd|linear search|prime|is anagram|two sum|reverse words|reverse number|reverse integer|is prime|main|solution|test.*|helper|solve)$",
                title,
            ):
                continue
            if any(
                isinstance(
                    v,
                    (
                        ast.Import,
                        ast.ImportFrom,
                        ast.Global,
                        ast.Nonlocal,
                        ast.ClassDef,
                    ),
                )
                for v in ast.walk(f)
            ):
                continue
            desc = ast.get_docstring(f) or ""
            if desc:
                f.body = f.body[1:]
            if not f.body:
                continue
            for v in ast.walk(f):
                if isinstance(v, ast.arg):
                    v.annotation = None
                if isinstance(v, ast.FunctionDef):
                    v.returns = None
            names = {
                v.id
                for v in ast.walk(f)
                if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Load)
            }
            defined = (
                {
                    v.id
                    for v in ast.walk(f)
                    if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)
                }
                | {v.arg for v in ast.walk(f) if isinstance(v, ast.arg)}
                | {f.name}
            )
            if names - defined - set(dir(builtins)) - {"math"} or names & {
                "open",
                "exec",
                "eval",
                "print",
                "input",
                "__import__",
                "exit",
                "quit",
                "compile",
                "getattr",
                "setattr",
                "globals",
                "locals",
                "breakpoint",
            }:
                continue
            try:
                code = (
                    ("import math\n" if "math" in names else "") + ast.unparse(f) + "\n"
                )
                compile(code, "body", "exec")
            except Exception:
                continue
            if (
                len(pieces(code)) > 165
                or len(code) < 42
                or "return" not in code
                or "__" in code
            ):
                continue
            selected[f.name] = dict(
                title=title,
                desc=(
                    desc.strip().split("\n")[0][:105]
                    if desc and not desc.lstrip().startswith(">>>")
                    else ""
                ),
                code=code,
                url=root + path,
            )
    return selected


def algo_examples():
    rng = random.Random(678)
    for r in json.loads((R / "algorithms.json").read_text()).values():
        title = r["title"]
        for i in range(14):
            q = (
                title
                if i % 4 != 3 or len(r["desc"].split()) < 4
                else title + " " + r["desc"]
            )
            yield rng.choice(
                [
                    "",
                    "create a ",
                    "implement ",
                    "code for ",
                    "function for ",
                    "show me ",
                    "write python to ",
                    "can you do ",
                    "write a ",
                    "give me ",
                    "calculate ",
                    "find ",
                    "compute ",
                ]
            ) + q + rng.choice(
                ["", " in python", " algorithm", " function", " code", " example"]
            ), r[
                "code"
            ]


if __name__ == "__main__":
    import sys

    if "fetch" in sys.argv:
        s = rebuild()
        print(len(s))
        print(", ".join(s))
        (R / "algorithms.json").write_text(json.dumps(s, indent=2) + "\n")
    else:
        from train import fit

        fit("algos", algo_examples(), 32, 224, 160, 20, 9, 40, threads=3, lr=0.005)
