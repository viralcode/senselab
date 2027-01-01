"""Optional evaluation. Only literal JSON test pairs are read from MBPP.
Never execute downloaded tests, reference code or setup statements.
"""
import ast
import json
import signal
import subprocess
import sys
from pathlib import Path
from build import ROOT, load, load_studio


def literal(node):
    x = ast.literal_eval(node)
    # Round-trip exactly. The browser cannot preserve sets, tuples or
    # integer dictionary keys when passing arguments to Python.
    raw = json.dumps(x, allow_nan=False)
    if len(raw) > 3000 or json.loads(raw) != x:
        raise ValueError
    return x


def extract(src):
    (statement,) = ast.parse(src.strip()).body
    if not isinstance(statement, ast.Assert) or not isinstance(
        statement.test, ast.Compare
    ):
        raise ValueError
    cond = statement.test
    if len(cond.ops) != 1 or not isinstance(cond.ops[0], ast.Eq):
        raise ValueError
    call = cond.left
    if (
        not isinstance(call, ast.Call)
        or call.keywords
        or not isinstance(call.func, ast.Name)
    ):
        raise ValueError
    return call.func.id, [literal(a) for a in call.args], literal(cond.comparators[0])


def questions(records, ids):
    cases = {}
    for i, q, assertions, setup in records:
        if i not in ids or (setup or "").strip() or len(assertions) < 3:
            continue
        try:
            rows = [extract(s) for s in assertions]
            if len(set(r[0] for r in rows)) != 1:
                continue
            cases[i] = (q, [(a, y) for _, a, y in rows])
        except (SyntaxError, ValueError, TypeError, OverflowError):
            pass
    return cases


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def timeout(*args):
    raise TimeoutError


def measure(records, ids, translation=False):
    cases = questions(records, ids)
    print("Eligible tasks", len(cases), flush=True)
    js = """const {meta,queries}=JSON.parse(require("node:fs").readFileSync(0));
    const writer=require("./writer"), {firstDraft}=require("./compose");
    const a=writer({...meta,bytes:null}),b=writer(meta);
    console.log(JSON.stringify(queries.map(q=>[firstDraft(a,q)?.code,firstDraft(b,q)?.code])));"""
    if translation:
        js = """const {meta,queries}=JSON.parse(require("node:fs").readFileSync(0));
        const writer=require("./writer"), {firstDraft}=require("./compose");
        const earlier=writer({...meta,program:null}),current=writer(meta);
        console.log(JSON.stringify(queries.map(q=>{
         const a=firstDraft(earlier,q),b=firstDraft(current,q),raw=current.translate(q);
         return [a?.code,b?.code,raw?.code,!!b?.translated];
        })));"""
    payload = json.dumps(
        dict(
            meta=load_studio() if translation else load(),
            queries=[q for q, _ in cases.values()],
        )
    ).encode()
    drafts = json.loads(
        subprocess.check_output(
            ["node", "-e", js], input=payload, cwd=ROOT, timeout=240
        )
    )
    tick = chr(96)
    scope = {}
    exec(
        (ROOT / "py-worker.js")
        .read_text()
        .split("py.runPython(String.raw" + tick)[1]
        .split(tick + ");")[0],
        scope,
    )
    signal.signal(signal.SIGALRM, timeout)

    def passes(code, examples):
        if not code or not code.startswith("def solve("):
            return False
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.3)
            for args, want in examples:
                scope["data"] = json.dumps(args)
                result = json.loads(scope["invoke"](code))
                if "value" not in result or not same(result["value"], want):
                    return False
            return True
        except Exception:
            return False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    scores = {}
    raw_hits = {}
    for (i, (_, rows)), (a, b, *other) in zip(cases.items(), drafts, strict=True):
        before = passes(a, rows)
        scores[i] = (before, before if a == b else passes(b, rows))
        if translation:
            raw, used = other
            if raw and passes(raw, rows):
                raw_hits[i] = raw
    result = dict(
        eligible=len(cases),
        excluded=len(ids) - len(cases),
        before=sum(a for a, b in scores.values()),
        after=sum(b for a, b in scores.values()),
        gained=[i for i, (a, b) in scores.items() if b and not a],
        lost=[i for i, (a, b) in scores.items() if a and not b],
    )
    if translation:
        from program_data import rows as training_rows, mixed, shape

        w = json.loads((ROOT / "program.json").read_text())
        train = mixed(training_rows("train", w["base"], 3120), w["variation"])
        known = {t["shape"] for t in train}
        result.update(
            raw_pass=list(raw_hits),
            raw_nonempty=sum(bool(d[2]) for d in drafts),
            raw_pass_unseen_structure=[
                i for i, code in raw_hits.items() if shape(code) not in known
            ],
            routed_to_translation=[i for i, d in zip(cases, drafts) if d[3]],
            changed_output=[i for i, d in zip(cases, drafts) if d[0] != d[1]],
        )
    print(result)
    return dict(
        summary=result,
        eligible_ids=list(cases),
        before_pass=[i for i, (a, b) in scores.items() if a],
        after_pass=[i for i, (a, b) in scores.items() if b],
    )


def main(records, translation=False):
    records = list(records)
    assert {r[0] for r in records} == set(range(1, 975))
    out = dict(
        development=measure(records, range(11, 511), translation),
        additional=measure(records, range(511, 975), translation),
    )
    (
        ROOT / ("program_public.json" if translation else "public_report.json")
    ).write_text(json.dumps(out, indent=2) + chr(10))


if __name__ == "__main__":
    rows = (json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines())
    main(
        (
            (r["task_id"], r["text"], r["test_list"], r.get("test_setup_code"))
            for r in rows
        ),
        "--translation" in sys.argv[2:],
    )
