"""Paired first draft evaluation. No test values cross into the writer."""
import json, subprocess, signal
from build import ROOT, load
from byte_data import TASKS, source
from public_eval import same
from semantic_data import training_pairs
from transfer_probes import LIST_PROBES, BYTE_PROBES
from evaluate import tasks, STEPS, ENDS, INPUTS

tests = {
    "trim": [([" Ab a  "], "ab a"), (["X"], "x"), ([""], "")],
    "hist": [(["A b a"], {"a": 2, "b": 1}), ([""], {}), (["Cat CAT"], {"cat": 2})],
    "pal": [(["Ab, ba!"], True), (["abc"], False), ([""], True)],
    "flat": [([[1, [2, [], [3]], 4]], [1, 2, 3, 4]), ([[]], []), ([[0]], [0])],
    "chunks": [
        ([[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4], [5]]),
        ([[], 1], []),
        ([[1], 4], [[1]]),
    ],
    "balanced": [(["a(b)c"], True), ([")("], False), (["(()"], False)],
    "common": [([[2, 1, 2, 4], [1, 2]], [2, 1]), ([[], [4]], []), ([[1], [1]], [1])],
    "spread": [([[2, -5, 8]], 13), ([[]], None), ([[6]], 0)],
    "running": [([[3, -1, 5]], [3, 2, 7]), ([[]], []), ([[0, 4]], [0, 4])],
    "diff": [([[3, -1, 5]], [-4, 6]), ([[]], []), ([[0, 4]], [4])],
    "groups": [
        ([["ab", "a", "xy"]], {"1": ["a"], "2": ["ab", "xy"]}),
        ([[]], {}),
        ([[""]], {"0": [""]}),
    ],
    "temp": [([32], 0), ([212], 100), ([-40], -40)],
    "median": [([[4, 1, 3]], 3), ([[5, 2]], 3.5), ([[]], None)],
    "binary": [([[1, 4, 6, 10], 6], 2), ([[], 2], -1), ([[1, 2, 2], 2], 1)],
    "gcd": [([9, 12], 3), ([7, 0], 7), ([-10, 15], 5)],
    "prime": [([7], True), ([1], False), ([49], False)],
    "pairs": [([[3, 2, 3, 1]], [[3, 2], [3, 1], [2, 1]]), ([[]], []), ([[4]], [])],
    "transpose": [
        ([[[1, 2, 3], [4, 5, 6]]], [[1, 4], [2, 5], [3, 6]]),
        ([[]], []),
        ([[[2]]], [[2]]),
    ],
    "mode": [([[2, 1, 1, 2, 1]], 1), ([[]], None), ([[9, 2]], 9)],
    "words": [(["A bird runs"], "runs bird A"), ([""], ""), (["one"], "one")],
}


def timeout(*args):
    raise TimeoutError()


def main(extension=None, workflows=False):
    meta = load()
    if extension is not None:
        meta["bytes"] = extension
    old = set(q.lower() for q, _ in training_pairs()[0])
    additions = set(q for phrases, *_ in TASKS.values() for q in phrases.split("|"))
    assert (old | additions).isdisjoint(
        [q.lower() for q, _ in BYTE_PROBES] + [q.lower() for q in LIST_PROBES]
    )
    rewrite = dict(zip([q for q, _ in STEPS + ENDS], LIST_PROBES, strict=True))
    suites = {
        "byte_tasks": dict((q, tests[k]) for q, k in BYTE_PROBES),
        "new_workflows": {
            " then ".join(rewrite[c] for c in q.split(" then ")): list(
                zip([[x] for x in INPUTS], y)
            )
            for q, y in tasks(3067)
        },
    }
    if extension is not None and not workflows:
        del suites["new_workflows"]
    prompts = [q for suite in suites.values() for q in suite]
    js = """const {meta,prompts,train}=JSON.parse(require('node:fs').readFileSync(0));
    const {firstDraft}=require('./compose'), writer=require('./writer');
    const prev=writer({...meta,bytes:null}),net=writer(meta);
    const rows=prompts.map(q=>[firstDraft(prev,q)?.code,firstDraft(net,q)?.code]);
    console.log(JSON.stringify({rows,generated:train.map(q=>net.byteDraft(q,true)?.code)}));"""
    answers = json.loads(
        subprocess.check_output(
            ["node", "-e", js],
            input=json.dumps(
                dict(
                    meta=meta,
                    prompts=prompts,
                    train=[v[0].split("|")[0] for v in TASKS.values()],
                )
            ).encode(),
            cwd=ROOT,
            timeout=120,
        )
    )
    rows = dict(zip(prompts, answers["rows"], strict=True))
    scope = {}
    tick = chr(96)
    exec(
        (ROOT / "py-worker.js")
        .read_text()
        .split("py.runPython(String.raw" + tick)[1]
        .split(tick + ");")[0],
        scope,
    )
    signal.signal(signal.SIGALRM, timeout)

    def passes(code, cases):
        if not code:
            return False
        signal.setitimer(signal.ITIMER_REAL, 0.25)
        try:
            for args, want in cases:
                scope["data"] = json.dumps(args)
                actual = json.loads(scope["invoke"](code))
                if "error" in actual or not same(actual["value"], want):
                    return False
            return True
        except Exception:
            return False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    scores = {}
    for name, suite in suites.items():
        results = [
            [passes(code, cases) for code in rows[q]] for q, cases in suite.items()
        ]
        scores[name] = dict(
            total=len(results),
            before=sum(a for a, b in results),
            after=sum(b for a, b in results),
            regressions=sum(a and not b for a, b in results),
            failed=[q for q, (_, ok) in zip(suite, results) if not ok],
        )
        print(name, {k: v for k, v in scores[name].items() if k != "failed"})
    scores["byte_training_replay"] = dict(
        total=len(TASKS),
        exact=sum(
            a == source(k) for k, a in zip(TASKS, answers["generated"], strict=True)
        ),
    )
    print(scores["byte_training_replay"])
    if extension is not None:
        return scores
    (ROOT / "learning_report.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
