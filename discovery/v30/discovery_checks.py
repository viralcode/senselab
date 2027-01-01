"""Program discovery on new tasks. Only the first three pairs go to Node."""
import json, subprocess
from build import ROOT, load

numbers = [
    [2, -3, 4, 2, 0],
    [-5, 1, -1, 2, 3],
    [-4, 3, -3, 0, -4],
    [-9, 7, -7, 0, 1],
    [],
    [3, -1, 4, -2, 0, 3],
    [-2, -2, 1],
]
text = [
    " This is NEW",
    "A  B a",
    "my Name IS   home",
    "  bright Blue  SKY ",
    "",
    "a  a A b",
    "a a a",
]
words = [
    [" z ", "Ana", "", "z", "bird"],
    [" Ab  ", "", "B", "b", "a"],
    ["IT", " it", "  ", "yellow"],
    [],
    ["x", "XX", "X", "abc"],
    [" cat ", "DOG"],
    ["one", "ONE", "one"],
]


def distinct(a):
    return list(dict.fromkeys(a))


tasks = [
    (
        "sorted magnitudes without duplicates",
        numbers,
        lambda a: sorted(set(map(abs, a))),
    ),
    (
        "sum squares of positive entries",
        numbers,
        lambda a: sum(x * x for x in a if x > 0),
    ),
    (
        "reverse all even numbers",
        numbers,
        lambda a: [x for x in reversed(a) if x % 2 == 0],
    ),
    ("ascending distinct nonzero numbers", numbers, lambda a: sorted(set(a) - {0})),
    ("count distinct absolute values", numbers, lambda a: len(set(map(abs, a)))),
    (
        "sum squares of adjacent differences",
        numbers,
        lambda a: sum((x - y) ** 2 for x, y in zip(a, a[1:])),
    ),
    (
        "take the first three odd values in descending order",
        numbers,
        lambda a: sorted([x for x in a if x % 2], reverse=True)[:3],
    ),
    (
        "deduplicate followed by a running sum",
        numbers,
        lambda a: [sum(distinct(a)[: i + 1]) for i in range(len(distinct(a)))],
    ),
    ("lowercase slug", text, lambda s: "-".join(s.lower().split())),
    ("sorted lowercase word set", text, lambda s: sorted(set(s.lower().split()))),
    ("reverse uppercase words", text, lambda s: s.upper().split()[::-1]),
    (
        "number of unique words ignoring case",
        text,
        lambda s: len(set(s.lower().split())),
    ),
    ("word length histogram keys", text, lambda s: sorted(set(map(len, s.split())))),
    (
        "trim and remove blank strings",
        words,
        lambda a: [s.strip() for s in a if s.strip()],
    ),
    ("sorted lengths of each string", words, lambda a: sorted(map(len, a))),
    (
        "lowercase and join with hyphens",
        words,
        lambda a: "-".join(s.lower() for s in a),
    ),
]
transfer = [
    ("total of distinct magnitudes", numbers, lambda a: sum(set(map(abs, a)))),
    (
        "first three sorted distinct magnitudes",
        numbers,
        lambda a: sorted(set(map(abs, a)))[:3],
    ),
    (
        "unique sorted magnitudes largest first",
        numbers,
        lambda a: sorted(set(map(abs, a)), reverse=True),
    ),
    ("length of a lowercase slug", text, lambda s: len("-".join(s.lower().split()))),
    (
        "lowercase word set length order",
        text,
        lambda s: list(map(len, sorted(set(s.lower().split())))),
    ),
    (
        "running totals on unique sorted magnitudes",
        numbers,
        lambda a: [
            sum(sorted(set(map(abs, a)))[: i + 1]) for i in range(len(set(map(abs, a))))
        ],
    ),
]


def discover(suite, skills):
    data = dict(
        skills=skills,
        rows=[
            [dict(args=[a], want=f(a)) for a in inputs[:3]] for _, inputs, f in suite
        ],
    )
    js = """const p=require('./induction')(),{skills,rows}=JSON.parse(require("node:fs").readFileSync(0));
    console.log(JSON.stringify(rows.map(r=>p.discover(r,skills))))"""
    return json.loads(
        subprocess.check_output(
            ["node", "-e", js], input=json.dumps(data).encode(), cwd=ROOT
        )
    )


def main():
    tick = chr(96)
    scope = {}
    exec(
        (ROOT / "py-worker.js")
        .read_text()
        .split("py.runPython(String.raw" + tick)[1]
        .split(tick + ");")[0],
        scope,
    )

    def measure(suite, skills):
        results = []
        for (label, inputs, fn), r in zip(suite, discover(suite, skills), strict=True):
            if not r:
                results.append(dict(task=label, status="no solution"))
                continue
            checks = []
            for x in inputs:
                scope["data"] = json.dumps([x])
                reply = json.loads(scope["invoke"](r["code"]))
                checks.append("value" in reply and reply["value"] == fn(x))
            assert all(checks[:3])
            results.append(
                dict(
                    task=label,
                    status="pass" if all(checks) else "overfit",
                    path=r["path"],
                    attempts=r["attempts"],
                    units=r["units"],
                    source_bytes=len(r["code"].encode()),
                    path_bytes=len(json.dumps(r["path"]).encode()),
                )
            )
        return results

    discovery = measure(tasks, [])
    # Only the earlier tasks may contribute to transfer. No target programs are passed.
    learned = [r for r in discovery if r["status"] == "pass"]
    js = """const {meta,learned}=JSON.parse(require("node:fs").readFileSync(0));
    const algebra=require("./induction")(),net=require("./writer")(meta);
    const lib=require("./experience").learnLibrary(net,algebra);
    for(const r of learned)lib.save(r.task,algebra.emit(r.path),r.path,7);
    console.log(JSON.stringify(lib.skills()));"""
    skills = json.loads(
        subprocess.check_output(
            ["node", "-e", js],
            input=json.dumps(dict(meta=load(), learned=learned)).encode(),
            cwd=ROOT,
        )
    )
    cold = measure(transfer, [])
    warm = measure(transfer, skills)
    paired = [
        (a, b) for a, b in zip(cold, warm) if a["status"] == b["status"] == "pass"
    ]
    correct = lambda rs: sum(r["status"] == "pass" for r in rs)
    summary = dict(
        tasks=len(tasks),
        correct=correct(discovery),
        overfit=sum(r["status"] == "overfit" for r in discovery),
        transfer=len(transfer),
        cold=correct(cold),
        warm=correct(warm),
        paired=len(paired),
        cold_expansions=sum(a["attempts"] for a, b in paired),
        warm_expansions=sum(b["attempts"] for a, b in paired),
        python_bytes=sum(r["source_bytes"] for r in learned),
        path_bytes=sum(r["path_bytes"] for r in learned),
    )
    print(summary)
    (ROOT / "discovery_report.json").write_text(
        json.dumps(
            dict(summary=summary, discovery=discovery, cold=cold, warm=warm), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
