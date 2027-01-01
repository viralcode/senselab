"""Run bounded generated scripts against independently specified sequences."""
import json, random, subprocess
from build import ROOT, load

cases = [
    ("write a loop that terminates at 10, loop should print 1 - 10", range(1, 11)),
    ("print 1-10", range(1, 11)),
    ("print 1 to 10", range(1, 11)),
    ("loop from -4 to -1", range(-4, 0)),
    ("count down from 9 to 1 by 2", range(9, 0, -2)),
    ("print from 8 down to -2 by 2", range(8, -3, -2)),
    ("print 1 to 20 except 4", [i for i in range(1, 21) if i != 4]),
    ("print even numbers between 2 and 8", [2, 4, 6, 8]),
    ("display odd numbers from -5 to 8", range(-5, 9, 2)),
    ("sum of squares of multiples of 3 from 1 to 18", [819]),
    ("using a while loop print from 1 to 10", range(1, 11)),
    ("start at 3, step by 2 and stop at 12, print each number", [3, 5, 7, 9, 11]),
    ("print 3 through 11 exclusive", range(3, 11)),
    ("print squares from 1 to 8 skipping 4", [1, 4, 9, 25, 36, 49, 64]),
    ("print the sum of cubes from 1 to 7", [784]),
    ("print numbers starting at 0 and ending at 5", range(6)),
    ("countdown from 5", range(5, -1, -1)),
    ("print 4 to 4 exclusive", []),
    ("print 4 through 4", [4]),
    ("print 1 to 10 by 4", [1, 5, 9]),
]
rng = random.Random(5518)
for _ in range(100):
    start, end = rng.sample(range(-120, 121), 2)
    step = rng.randint(1, 9)
    direction = 1 if end > start else -1
    mode = rng.choice(["while", "for"])
    exclusive = rng.choice([True, False])
    skip = rng.choice(range(min(start, end), max(start, end) + 1))
    transform = rng.choice(["squares", "cubes", "double", "triple"])
    parity = rng.choice(["even", "odd"])
    q = f"use a {mode} loop to print {transform} of {parity} numbers from {start} to {end} by {step} except {skip}"
    if exclusive:
        q += " exclusive"
    answer = []
    for i in range(start, end if exclusive else end + direction, direction * step):
        if i != skip and i % 2 == int(parity == "odd"):
            answer.append(
                {"squares": i * i, "cubes": i**3, "double": 2 * i, "triple": 3 * i}[
                    transform
                ]
            )
    cases.append((q, answer))
reject = [
    "write a loop that terminates at 10, print 1 to 9",
    "loop from 1 to 8 by 0",
    "print 1 through 5 by -1",
    "print even and odd numbers from 2 through 9",
    "print 1 to 90000",
    "print from 1.5 to 9",
    "print prime numbers from 1 to 10",
    "print multiples of 0 from 1 to 8",
    "print 2 through 4 inclusive exclusive",
    "print from 2 to 8 skip",
]
expressions = [
    lambda x: x * x + 3,
    lambda x: 3 * x + 2,
    lambda x: abs(x - 3) * 2,
    lambda x: (x + 1) ** 2,
    lambda x: x * x - x,
    lambda x, y: x * y + 2,
    lambda x, y: abs(x - y),
    lambda x, y: x * x + y * y,
]
inputs = [(-3, 4), (-1, -5), (0, 2), (2, 1), (6, 3)]
examples = [
    [
        dict(args=t[: f.__code__.co_argcount], want=f(*t[: f.__code__.co_argcount]))
        for t in inputs
    ]
    for f in expressions
]
js = """
const {meta,qs,examples}=JSON.parse(require('fs').readFileSync(0));
const net=require('./writer')(meta), {firstDraft}=require('./compose');
const {emitRange,synthesize}=require('./constraints'),starter=require('./fit.cjs')(net);
const rows=qs.map(q=>{
const a=firstDraft(net,q),b=firstDraft(net,q,starter);
if(a?.code!==b?.code)throw Error(q);
return a?.spec?[a.code,emitRange(a.spec,true),a.stdout]:a?.reason||null;
});
console.log(JSON.stringify([rows,examples.map(synthesize)]));
"""
qs = [q for q, _ in cases] + reject
payload = json.dumps(dict(meta=load(), qs=qs, examples=examples)).encode()
rows, functions = json.loads(
    subprocess.check_output(["node", "-e", js], input=payload, cwd=ROOT)
)
# Use the offline worker's own restricted Python evaluator.
worker = (
    (ROOT / "py-worker.js")
    .read_text()
    .split("py.runPython(String.raw`")[1]
    .split("`);")[0]
)
scope = {}
exec(worker, scope)


def evaluate(code, args):
    scope["data"] = json.dumps(args)
    return json.loads(scope["invoke"](code))


for (q, values), row in zip(cases, rows):
    assert isinstance(row, list), (q, row)
    want = "".join(str(x) + "\n" for x in values)
    assert row[2] == want.rstrip("\n"), q
    for code in row[:2]:
        wrapped = "def solve():\n" + "".join(
            "    " + line + "\n" for line in code.splitlines()
        )
        result = evaluate(wrapped, [])
        assert result.get("stdout") == want, (q, code, result)
for q, row in zip(reject, rows[len(cases) :], strict=True):
    assert isinstance(row, str) and row, (q, row)
for code, f in zip(functions, expressions, strict=True):
    assert code, f
    for t in inputs + [(8, -2), (-7, 5), (3, 9)]:
        args = t[: f.__code__.co_argcount]
        assert evaluate(code, args).get("value") == f(*args), (code, args)
print(
    len(cases),
    "range cases with two emissions each,",
    len(reject),
    "rejections,",
    len(functions),
    "synthesized functions",
)
