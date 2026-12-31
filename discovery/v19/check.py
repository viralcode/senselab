"""Check emitted loop programs on independent labels. Test lists never enter the solver."""

import json, ast, subprocess, statistics
from tasks import W
from tasks import ROOT, tasks, outside, inputs, tests

specs = {**tasks, **outside}
long_lists = inputs(11009, 128, 11, 18, 8)


def check(source, rows):
    # Restrict the compiler output to the numeric loop language before execution.
    tree = ast.parse(source)
    for n in ast.walk(tree):
        if not isinstance(
            n,
            (
                ast.Module,
                ast.FunctionDef,
                ast.arguments,
                ast.arg,
                ast.Assign,
                ast.Name,
                ast.Store,
                ast.Load,
                ast.For,
                ast.Call,
                ast.Compare,
                ast.Gt,
                ast.Mod,
                ast.Eq,
                ast.IfExp,
                ast.BinOp,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Pow,
                ast.Constant,
                ast.Tuple,
                ast.Return,
            ),
        ):
            raise ValueError(type(n))
        if isinstance(n, ast.Call):
            assert isinstance(n.func, ast.Name) and n.func.id in (
                "enumerate",
                "max",
                "min",
                "abs",
            )
        if isinstance(n, ast.Constant):
            assert type(n.value) == int and n.value in (0, 1, 2)
    assert len(tree.body) == 1 and tree.body[0].name == "solve"
    ns = {"__builtins__": dict(enumerate=enumerate, max=max, min=min, abs=abs)}
    exec(compile(tree, "candidate", "exec"), ns)
    return sum(ns["solve"](xs) == target for xs, target in rows)


def bench():
    subprocess.run(["node", str(ROOT / "bench.js")], check=True)
    raw = json.loads((W / "raw.json").read_text())
    for r in raw:
        fn = specs[r["name"]]
        if r["matches"]:
            assert check(r["source"], r["examples"]) == 8
            assert check(r["source"], [(x, fn(x)) for x in tests]) == r["hits"]
        r["asked"] = []
    for j in range(3):
        req = []
        for idx, r in enumerate(raw):
            c = r.get("active", r).get("challenge")
            if c:
                xs = c["xs"]
                assert xs not in long_lists
                r["asked"].append([xs, specs[r["name"]](xs)])
                req.append([idx, r["examples"] + r["asked"], r["guided"]])
        if not req:
            break
        (W / "feedback.json").write_text(json.dumps(req))
        subprocess.run(["node", str(ROOT / "feedback.js")], check=True)
        for idx, out in json.loads((W / "revised.json").read_text()):
            raw[idx]["active"] = out
    for r in raw:
        fn = specs[r["name"]]
        vals = [(x, fn(x)) for x in long_lists]
        for prefix, result in [("initial", r), ("active", r.get("active", r))]:
            r[prefix + "_long"] = (
                check(result["source"], vals) if result["matches"] else 0
            )
            if prefix == "active" and result["matches"]:
                given = r["examples"] + r["asked"]
                assert check(result["source"], given) == len(given)
    summary = []
    for guided in [True, False]:
        for group in ["core", "stretch"]:
            rs = [r for r in raw if r["group"] == group and r["guided"] == guided]
            summary.append(
                dict(
                    group=group,
                    guided=guided,
                    tasks=len(rs),
                    exact=sum(r["hits"] == 128 for r in rs),
                    initial_long=sum(r["initial_long"] == 128 for r in rs),
                    active_long=sum(r["active_long"] == 128 for r in rs),
                    questions=sum(len(r["asked"]) for r in rs),
                    median_rank=statistics.median(
                        r["rank"] for r in rs if r["matches"]
                    ),
                )
            )
    print(summary)
    (ROOT / "loop_report.json").write_text(
        json.dumps(dict(summary=summary, details=raw), indent=2) + "\n"
    )


if __name__ == "__main__":
    bench()
