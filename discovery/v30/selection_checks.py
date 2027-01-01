"""Regression for ordinal requests and generalization within the rank family."""
import ast
import itertools
import json
import random
import signal
import subprocess
from build import ROOT, load

# Development checks for the parsed constraints. No prompt text goes to the trainer.
screenshot = "Find the second largest unique number without sorting"
cases = [
    (screenshot, 2, True, True),
    ("Find the second largest unique number", 2, True, True),
    ("Without sorting, give me the second highest distinct value", 2, True, True),
    (
        "Write a Python function to return the second-largest distinct integer in a list without using sorted()",
        2,
        True,
        True,
    ),
    ("Give me the runner-up, skipping duplicates", 2, True, True),
    ("2nd biggest number in an array, ignore ties", 2, True, True),
    ("Find the second highest salary, no sorting", 2, True, True),
    ("Return the second greatest different entry in a single pass", 2, True, True),
    ("Second highest without sorting, O(n) time and O(1) space", 2, True, True),
    ("Find the second highest number including duplicates", 2, True, False),
    ("Get the second highest score counting ties", 2, True, False),
    ("Second lowest distinct number", 2, False, True),
    ("What is the 2nd-smallest unique value without sorting?", 2, False, True),
    ("second minimum, keep duplicates", 2, False, False),
    ("Get the second smallest including duplicates without sorting", 2, False, False),
    ("Third greatest distinct number in a list", 3, True, True),
    ("3rd highest value counting duplicates", 3, True, False),
    ("4th smallest distinct value", 4, False, True),
    ("Find the fifth lowest number with duplicates", 5, False, False),
    ("Give the tenth largest distinct value without sorting", 10, True, True),
    ("Find the 13th smallest unique number", 13, False, True),
    ("Select the kth largest unique integer without sorting", None, True, True),
    ("Select the k-th smallest integer including duplicates", None, False, False),
    ("Find the nth smallest distinct value", None, False, True),
    ("kth greatest counting duplicates", None, True, False),
    ("Largest distinct value without sorting", 1, True, True),
    ("Get the largest unique number", 1, True, True),
    ("Lowest number without sorting", 1, False, True),
]
refusals = [
    "Return the second largest and third smallest number",
    "give the 0th smallest entry",
    "find the second largest distinct value including duplicates",
    "compute the second largest odd number without sorting",
    "return the index of the second lowest value",
    "find the 2nd and 4th smallest",
    "get the second largest value that occurs exactly once",
    "get the second largest by sorting",
    "find the second highest unique number using a heap",
    "get the second smallest or return -1 if missing",
    "get the second highest and also the mean",
    "Find the two largest numbers without sorting",
    "Return the first two largest unique numbers",
]
controls = [
    "Find all the unique pairs of numbers in this list",
    "get the largest number",
    "find the minimum",
    "sort numbers in descending order",
    "sort largest first",
    "sort smallest first",
    "reverse the list",
    "keep the first three elements then sum the list",
    "second column of a matrix",
    'print "second largest without sorting"',
    "count distinct elements",
]


def stop(*args):
    raise TimeoutError()


def main():
    js = """const {meta,qs,refusals,controls}=JSON.parse(require('node:fs').readFileSync(0));
    const writer=require('./writer'),{firstDraft}=require('./compose');
    const assert=require("node:assert/strict");
    const a=writer({...meta,selection:null}),b=writer(meta);
    const starter=require('./fit.cjs')(b);
    const prior=qs.map(q=>firstDraft(a,q)?.code);
    const rows=qs.map(q=>{
      const d=firstDraft(b,q);
      assert(d?.selection,q+" "+d?.reason);
      assert.equal(d.code,b.byteDraft(q,true)?.code);
      assert.equal(d.code,firstDraft(b,q,starter)?.code);
      return {d,tests:b.selectionRules.examples(d.selection)};
    });
    for(const q of refusals)assert(firstDraft(b,q)?.reason,q);
    for(const q of controls)assert.equal(firstDraft(a,q)?.code,firstDraft(b,q)?.code,q);
    const linked=["keep positive numbers then find the second largest unique value without sorting","second smallest distinct number after take absolute values"].map(q=>firstDraft(b,q)?.code);
    console.log(JSON.stringify({prior,rows,linked}));"""
    payload = dict(
        meta=load(), qs=[r[0] for r in cases], refusals=refusals, controls=controls
    )
    result = json.loads(
        subprocess.check_output(
            ["node", "-e", js], input=json.dumps(payload).encode(), cwd=ROOT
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
    signal.signal(signal.SIGALRM, stop)

    def run(code, args, forbid_sort=True):
        scope["forbid_sort"] = forbid_sort
        scope["data"] = json.dumps(args)
        signal.setitimer(signal.ITIMER_REAL, 0.25)
        try:
            return json.loads(scope["invoke"](code or ""))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    rng = random.Random(3072)
    inputs = [
        [],
        [0],
        [5, 5, 5],
        [-9, -4, -7, -4],
        [9, 9, 4, 7, 7, -1],
        [7, 9, 9, 7, 4, 4],
        [1.5, 1.5, 0.7, 0, -4.25],
        list(range(21)),
        list(range(20, -1, -1)),
    ]
    inputs += [
        [rng.randrange(-15, 16) for _ in range(rng.randrange(2, 50))] for _ in range(48)
    ]

    def oracle(values, k, high, distinct):
        ordered = sorted(set(values) if distinct else values, reverse=high)
        return ordered[k - 1] if 1 <= k <= len(ordered) else None

    def ok(value, want):
        return (
            "value" in value
            and not isinstance(value["value"], bool)
            and value["value"] == want
        )

    previous = checks = 0
    for (q, k, high, distinct), old, row in zip(
        cases, result["prior"], result["rows"], strict=True
    ):
        d = row["d"]
        code = d["code"]
        assert [d["selection"][t] for t in ["k", "high", "distinct"]] == [
            k,
            high,
            distinct,
        ], q
        tree = ast.parse(code)
        if k == 2:
            assert sum(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)) == 1
            assert not any(
                isinstance(n, (ast.Call, ast.List, ast.ListComp, ast.Set, ast.Dict))
                for n in ast.walk(tree)
            )
        before = True
        for j, data in enumerate(inputs):
            rank = k if k is not None else j % 17
            args = [data] if k is not None else [data, rank]
            want = oracle(data, rank, high, distinct)
            if before:
                before = ok(run(old, args, d["selection"]["noSort"]), want)
            assert ok(run(code, args), want), (q, args, want)
            checks += 1
        previous += before
        for check in row["tests"]:
            args = check["args"]
            assert check["want"] == oracle(
                args[0], args[1] if k is None else k, high, distinct
            )
    assert ok(run(result["linked"][0], [[-9, 2, 4, 4, 1]]), 2)
    assert ok(run(result["linked"][1], [[-4, 2, 3, -2]]), 3)
    assert (
        "excludes sorting"
        in run("def solve(data):\n    return sorted(set(data))[-2]", [[7, 1, 5]])[
            "error"
        ]
    )
    assert (
        "excludes sorting"
        in run("def solve(data):\n    data.sort()\n    return data[-2]", [[7, 1, 5]])[
            "error"
        ]
    )
    # Exhaust the small input domain for the exact failure including all
    # orders and repetitions. Only run code emitted by the current decoder.
    env = {}
    exec(result["rows"][0]["d"]["code"], {"__builtins__": {}}, env)
    exhaustive = 0
    for n in range(7):
        for seq in itertools.product((-3, -1, 0, 2, 8), repeat=n):
            data = list(seq)
            assert env["solve"](data) == oracle(data, 2, True, True)
            assert data == list(seq)
            exhaustive += 1
    summary = dict(
        prompts=len(cases),
        before=previous,
        after=len(cases),
        inputs_per_prompt=len(inputs),
        executions=checks,
        exhaustive_small_lists=exhaustive,
        abstentions=len(refusals),
        unchanged_controls=len(controls),
        workflows=len(result["linked"]),
    )
    print(summary)
    (ROOT / "selection_report.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
