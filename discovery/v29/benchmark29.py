"""Score first drafts and a separately labelled one-visible-test condition."""

import ast, sys, json, hashlib, random
from collections import Counter
from pathlib import Path
from data29 import build, ROOT, fingerprint
from runtime29 import infer
from transfer import grid
from humaneval29 import tasks as human_tasks

sys.path.insert(0, str(ROOT.parent / "v22"))
from benchmark import execute, preload
from tasks import rows


def shape(c):
    tree = ast.parse(c)
    # Collapse local variable names and formatting, retain constants and call names.
    names = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            n.name = "solve"
        if isinstance(n, ast.arg):
            names.setdefault(n.arg, "v" + str(len(names)))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.setdefault(n.id, "v" + str(len(names)))
    for n in ast.walk(tree):
        if isinstance(n, ast.arg):
            n.arg = names[n.arg]
        if isinstance(n, ast.Name):
            n.id = names.get(n.id, n.id)
    return ast.dump(tree)


def cross():
    rng = random.Random(9871)
    matrices = [
        [],
        [[2]],
        [[1, 4, 0], [-2, 1, 3], [3, -4, 9]],
        [[0, 1], [2, 1], [1, 2]],
    ]
    for _ in range(8):
        matrices.append(
            [[rng.randint(-8, 9) for _ in range(rng.randint(1, 7))] for _ in range(6)]
        )
    for (a, b, c), _, fn in grid(True):
        yield dict(
            text=f"take {a} then {b} then {c}",
            test_list=[f"assert solve({x})=={fn(x)!r}" for x in matrices],
            test_setup_code="",
        )


def data(mbpp, human):
    d = {
        "mbpp": [t for t in rows(mbpp) if 11 <= t["task_id"] <= 510],
        "fresh": json.loads((ROOT / "fresh.json").read_text()),
        "grid": list(cross()),
        "human": human_tasks(human),
    }
    assert list(map(len, d.values())) == [500, 40, 36, 164]
    return d


def run(weights, mbpp, human, out, assisted):
    train, _ = build()
    meta = json.loads(weights.with_suffix(".json").read_text())
    assert (
        meta["statistics"]["sha256"] == fingerprint(train)
        and meta["statistics"]["history"][-1]["epoch"] == 26
    )
    qs = {q for q, c in train}
    sources = {c for q, c in train}
    shapes = {shape(c) for c in sources}
    lib = preload()
    summary = {}

    def review(code, t):
        outcome = execute(lib, code, t)
        return dict(
            outcome=outcome,
            sha256=hashlib.sha256(code.encode()).hexdigest(),
            exact=code in sources,
            structural=bool(outcome == "pass" and shape(code) in shapes),
        )

    def stats(records, key):
        res = [r[key] for r in records]
        return dict(
            outcomes=dict(Counter(r["outcome"] for r in res)),
            matches=sum(r["exact"] for r in res),
            matched_passes=sum(r["outcome"] == "pass" and r["exact"] for r in res),
            different_structure_passes=sum(
                r["outcome"] == "pass" and not r["structural"] for r in res
            ),
        )

    for group, tasks in data(mbpp, human).items():
        show = assisted and group in ("mbpp", "fresh")
        raw = infer(weights, [t["text"] for t in tasks], 0 if show else 1)
        records = []
        for i, (t, pred) in enumerate(zip(tasks, raw, strict=True)):
            code = pred["greedy"] if show else (pred[0]["code"] if pred else "")
            row = dict(
                id=t.get("task_id", i),
                prompt_match=t["text"].strip().lower() in qs,
                first=review(code, t),
            )
            if show:
                visible = {**t, "test_list": t["test_list"][:1]}
                assert len(t["test_list"]) >= 2
                choice = ""
                origin = "none"
                tries = 0
                for category, candidates in [
                    ("greedy", [code]),
                    ("beam", pred["beam"]),
                    ("edit", pred["edits"]),
                ]:
                    for candidate in candidates:
                        if not candidate:
                            continue
                        tries += 1
                        if execute(lib, candidate, visible) == "pass":
                            choice = candidate
                            origin = category
                            break
                    if choice:
                        break
                row.update(tries=tries, selected=origin, assisted=review(choice, t))
            records.append(row)
        report = dict(
            first=stats(records, "first"),
            prompt_matches=sum(r["prompt_match"] for r in records),
        )
        if show:
            report.update(
                assisted=stats(records, "assisted"),
                passing_sources=dict(
                    Counter(
                        r["selected"]
                        for r in records
                        if r["assisted"]["outcome"] == "pass"
                    )
                ),
                tested=sum(r["tries"] for r in records),
            )
        print(group, report, flush=True)
        summary[group] = dict(**report, records=records)
        out.write_text(json.dumps(summary, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    for name in ["weights", "mbpp", "human", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--assisted", action="store_true")
    run(**vars(p.parse_args()))
