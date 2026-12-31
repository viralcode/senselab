"""Evaluate browser-decoded source. Only exact, reviewed corpus outputs are executed."""

import json, random, subprocess, hashlib
from corpus import R, programs, EXCLUDE, source

cases = json.loads((R / "test_prompts.json").read_text())
train = {source(*spec) for spec in programs() if spec not in EXCLUDE}
assert {tuple(s) for s, _ in cases} == EXCLUDE
assert not train.intersection({source(*spec) for spec in EXCLUDE})
assert len(train) == 249
cmd = """const net=require('./writer.js')(require('./writer.json'))
const out=require('./test_prompts.json').flatMap(([_,qs])=>qs.map(q=>{
try {const r=net.generate(q);return {q,source:r.source,tokens:r.trace.length}}catch(e){return {q,error:e.message}}}))
console.log(JSON.stringify(out))"""
rows = json.loads(subprocess.check_output(["node", "-e", cmd], cwd=R))
rng = random.Random(257)


def nested(n):
    if n == 0:
        return rng.randint(-4, 4)
    return [nested(n - 1) for _ in range(rng.randint(0, 5))]


def leaves(data, indices=()):
    if type(data) == int:
        yield (indices[0] if len(indices) == 1 else indices), data
    else:
        for i, v in enumerate(data):
            yield from leaves(v, indices + (i,))


def check(spec, body):
    d, m, c = spec
    ns = {}
    assert body == source(*spec)
    exec(compile(body, "validated-output", "exec"), ns)
    fn = ns[body.split("(")[0].split()[1]]
    cases = [[], nested(d)] + [nested(d) for _ in range(126)]
    if spec == (2, "first", "eq"):
        cases[:6] = [
            [],
            [[], []],
            [[8, 3], [], [2, 7, 3]],
            [[7, 7], [7]],
            [[1, 2, 3], [4]],
            [[9, 2], [7, 5, 7]],
        ]
    for j, a in enumerate(cases):
        goal = 7 if j < 6 else rng.randint(-4, 4)

        def matches(x):
            return {
                "eq": x == goal,
                "even": x % 2 == 0,
                "odd": x % 2 == 1,
                "neg": x < 0,
                "pos": x > 0,
                "zero": x == 0,
                "lt": x < goal,
                "gt": x > goal,
            }[c]

        items = [(i, x) for i, x in leaves(a) if matches(x)]
        ix = [i for i, x in items]
        vs = [x for i, x in items]
        expected = {
            "first": next(iter(ix), None),
            "all": ix,
            "count": len(ix),
            "squares": sum(v * v for v in vs),
            "last": next(reversed(ix), None),
            "values": vs,
            "contains": bool(vs),
            "sum": sum(vs),
            "double": [v * 2 for v in vs],
        }[m]
        got = fn(a, goal) if c in ("gt", "eq", "lt") else fn(a)
        assert got == expected and type(got) == type(expected), (got, expected)
    return len(cases)


i = syntax = exact = 0
checked = {}
for s, qs in cases:
    spec = tuple(s)
    for q in qs:
        row = rows[i]
        i += 1
        body = row.get("source", "")
        assert row["q"] == q
        row["spec"] = spec
        try:
            assert body
            compile(body, "generated", "exec")
            syntax += 1
        except (SyntaxError, AssertionError):
            pass
        row["exact"] = body == source(*s)
        if row["exact"]:
            exact += 1
            if spec not in checked:
                checked[spec] = check(spec, body)
        else:
            print("MISMATCH", q)
stats = dict(
    training_functions=len(train),
    withheld=len(EXCLUDE),
    asked=len(rows),
    compiled=syntax,
    exact=exact,
    distinct_checked=len(checked),
    execution_checks=sum(checked.values()),
    export_sha256=hashlib.sha256((R / "writer.json").read_bytes()).hexdigest(),
)
print(stats)
assert rows[0]["exact"]
(R / "results.json").write_text(
    json.dumps(dict(summary=stats, rows=rows), indent=2) + "\n"
)
