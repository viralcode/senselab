"""Measure held-out source loss and execute free-generation predictions."""

import sys, json, hashlib, subprocess
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent


def batch_drafts(net, codec, prompts):
    """Left-align each prompt, forcing known tokens until the code marker."""
    import torch
    from inference import increment

    encoded = [([1] + codec.encode(q.strip()) + [2]) for q in prompts]
    result = [""] * len(prompts)
    order = sorted(
        (i for i, a in enumerate(encoded) if len(a) <= 160),
        key=lambda i: len(encoded[i]),
    )
    with torch.no_grad():
        for start in range(0, len(order), 32):
            indices = order[start : start + 32]
            seqs = [encoded[i] for i in indices]
            prefix = len(seqs[0])
            ids = torch.tensor([s[:prefix] for s in seqs])
            done = set()
            out = [[] for i in indices]
            cache = [None] * len(net.blocks)
            for t in range(prefix, 256):
                predicted = increment(net, ids, cache).argmax(-1).tolist()
                for j, (i, s) in enumerate(zip(indices, seqs)):
                    if j in done:
                        continue
                    if t < len(s):
                        predicted[j] = s[t]
                    elif predicted[j] < 8:
                        done.add(j)
                        if predicted[j] == 3:
                            try:
                                result[i] = codec.decode(out[j])
                            except UnicodeError:
                                pass
                    else:
                        out[j].append(predicted[j])
                if len(done) == len(indices):
                    break
                ids = torch.tensor(predicted)[:, None]
    return result


def predict(model, folder, prompts):
    from direct import open_writer, generate, torch
    from instructions import combos, instructions
    from compare import pack, measure

    torch.set_num_threads(1)
    net, codec = open_writer(model)
    held = json.loads((folder / "heldout.json").read_text())
    rows = [codec.row(q, c) for q, c in held]
    valid = [r for r in rows if r[1] < 200]
    result = measure(net, pack(valid, 256))
    result.update(functions=len(valid), total=len(rows))
    print("Flask", result, file=sys.stderr, flush=True)

    def draft(prompt):
        try:
            code, ok = generate(net, codec, prompt)
        except ValueError:
            return ""
        return code if ok else ""

    data = dict(flask=result, sets={})
    for name, pre in [("combined", ""), ("wording", "could you please ")]:
        cases = []
        for q, c, expected in combos(True):
            tests = [
                f"assert solve({x})=={expected(x)!r}"
                for x in [
                    [],
                    [0],
                    [-2, 0, 1, 3, 4],
                    [-5, -5, 2],
                    [0, 1, 3, 3],
                    [9, 3, -3, 2, -6],
                    [4, 4, 0],
                ]
            ]
            cases.append([pre + q, draft(pre + q), tests])
        data["sets"][name] = cases
    texts = {c for _, c in instructions()}
    if model.name == "mixed":
        from broaden import exercises

        texts.update(c for q, c in exercises() if len(codec.row(q, c)[0]) <= 192)
    data["seen"] = sorted(hashlib.sha256(c.encode()).hexdigest() for c in texts)
    data["drafts"] = batch_drafts(net, codec, prompts)
    return data


def main(model, folder, mbpp, output):
    sys.path.insert(0, str(ROOT.parent / "v22"))
    from benchmark import execute, preload
    from tasks import rows

    dataset = [r for r in rows(mbpp) if 11 <= r["task_id"] <= 510]
    assert len(dataset) == 500 and __debug__
    child = subprocess.run(
        [sys.executable, __file__, "--predict", str(model), str(folder)],
        input=json.dumps([r["text"] for r in dataset]),
        capture_output=True,
        text=True,
    )
    if child.returncode:
        raise RuntimeError(child.stderr)
    data = json.loads(child.stdout)
    lib = preload()
    report = dict(heldout=data["flask"])
    for k, items in data["sets"].items():
        checks = [
            dict(
                prompt=q,
                code=c,
                result=execute(lib, c, dict(test_list=t, test_setup_code="")),
            )
            for q, c, t in items
        ]
        report[k] = dict(
            summary=dict(Counter(r["result"] for r in checks)), outputs=checks
        )
    outputs = data["drafts"]
    digest = lambda c: hashlib.sha256(c.encode()).hexdigest()
    runs = [
        dict(
            task=r["task_id"],
            outcome=execute(lib, c, r),
            sha256=digest(c),
            instruction_match=digest(c) in data["seen"],
        )
        for c, r in zip(outputs, dataset, strict=True)
    ]
    report["mbpp"] = dict(
        summary=dict(Counter(t["outcome"] for t in runs)),
        exact_instruction_copies=sum(t["instruction_match"] for t in runs),
        results=runs,
    )
    for k, v in report.items():
        print(k, v.get("summary", v))
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--predict":
        print(
            json.dumps(
                predict(Path(sys.argv[2]), Path(sys.argv[3]), json.load(sys.stdin))
            )
        )
    else:
        main(*map(Path, sys.argv[1:]))
