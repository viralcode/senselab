"""Fresh arithmetic tasks. Score independently on new input rows with/without the neural guide."""

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

from benchmark import execute, preload
from export import pack
from shared import R


def apply_operator(op, x, y):
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "min":
        return min(x, y)
    if op == "max":
        return max(x, y)
    if op == "abs":
        return abs(x)
    if op == "square":
        return x * x
    if op == "%":
        return x % y
    return x // y


def tasks(independent=False):
    rng = random.Random(72525)
    seen = set()
    while len(seen) < 80:
        arity = 1 + len(seen) % 3
        depth = 1 + len(seen) // 20
        if independent:
            xs = [[rng.randint(-12, 18) for _ in range(arity)] for i in range(22)]
        else:
            xs = [
                list(row)
                for row in zip(*(rng.sample(range(-12, 19), 22) for _ in range(arity)))
            ]
        columns = list(map(list, zip(*xs)))
        vals = columns[0]
        atoms = columns + [[n] * 22 for n in [1, 2, 3, 4, 5]]
        expr = "a"
        for _ in range(depth):
            op = rng.choice(["+", "-", "*", "min", "max", "abs", "square", "//", "%"])
            idx = rng.randrange(len(atoms))
            col = atoms[idx]
            var = (list("abc"[:arity]) + list("12345"))[idx]
            if op in ["%", "//"] and 0 in col:
                break

            new = [apply_operator(op, x, y) for x, y in zip(vals, col)]
            if new == vals or max(map(abs, new)) > 100000:
                break
            vals = new
            expr = (
                op + "(" + expr + ")"
                if op in ("square", "abs")
                else op + "(" + expr + "," + var + ")"
            )
        else:
            if (
                expr in seen
                or len(set(vals[:6])) < 3
                or vals in columns
                or len(set(map(tuple, xs))) != 22
            ):
                continue
            seen.add(expr)
            yield {
                "target": expr,
                "depth": depth,
                "shown": list(zip(xs[:6], vals[:6])),
                "hidden": list(zip(xs[6:], vals[6:])),
            }


def score(lib, code, examples):
    checks = [f"assert solve{tuple(x)!r} == {y}" for x, y in examples]
    return execute(lib, code, {"test_setup_code": "", "test_list": checks})


def run(independent=False):
    dataset = list(tasks(independent))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "guide.bin"
        path.write_bytes(pack(["guide"]))
        s = """const fs=require('fs'), model=require('./decoder.js')(fs.readFileSync(process.argv[1])),
        {synthesize}=require('./synth.js'), rows=JSON.parse(fs.readFileSync(0,'utf8'));
        const result=rows.map(r=>[synthesize(r,model.guide),synthesize(r,()=>new Array(9).fill(.5))].map(x=>x?.source||""));
        process.stdout.write(JSON.stringify(result))"""
        result = json.loads(
            subprocess.check_output(
                ["node", "-e", s, str(path)],
                input=json.dumps([r["shown"] for r in dataset]).encode(),
                cwd=R,
            )
        )
    lib = preload()
    report = []
    for task, models in zip(dataset, result):
        row = {"target": task["target"], "depth": task["depth"]}
        for label, code in zip(["guided", "uniform"], models):
            row[label] = {
                "source": code,
                "shown": score(lib, code, task["shown"]),
                "hidden": score(lib, code, task["hidden"]),
            }
        report.append(row)
    for label in ["guided", "uniform"]:
        print(
            label,
            [
                (g, sum(x[label][g] == "pass" for x in report))
                for g in ("shown", "hidden")
            ],
        )
    (R / ("formulas.json" if independent else "arithmetic.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent", action="store_true")
    run(parser.parse_args().independent)
