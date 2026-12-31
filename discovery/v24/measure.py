"""Score fresh combinations with independent behavior checks and attribution."""

import json
import operator
import random
import sys
from pathlib import Path

import torch

from examples24 import HOLD, OPS, ROOT, WORDS, fill, records, slots
from train import load

sys.path.insert(0, str(ROOT.parent / "v22"))
from benchmark import execute, preload


def suite(paraphrase=False):
    # Targets below are computed with independent operations, never teacher tokens.
    fun = [
        lambda x: x,
        lambda x: x * x,
        lambda x: x * x * x,
        abs,
        lambda x: x + x,
        lambda x: x + 1,
        lambda x: x - 1,
        operator.neg,
    ]
    tests = [
        operator.gt,
        operator.lt,
        operator.ge,
        operator.le,
        operator.eq,
        operator.ne,
    ]
    labels = [
        "values",
        "squares",
        "cubes",
        "absolute values",
        "doubled values",
        "incremented values",
        "decremented values",
        "negated values",
    ]
    rng = random.Random(2480)
    for i, j in sorted(HOLD):
        for prefix, reduce in [
            ("return", list),
            ("sum", sum),
            ("sort", sorted),
            ("find the maximum of", lambda a: max(a, default=None)),
            ("find the minimum of", lambda a: min(a, default=None)),
        ]:
            for n in [13, -17]:
                prompt = f"{prefix} {labels[j]} of values {OPS[i]} {n}"
                if paraphrase:
                    prompt = f"from a list of numbers {WORDS[i]} {n}, {prefix} their {labels[j]}"
                if paraphrase == 2:
                    prompt = f"only consider numbers {WORDS[i]} {n} and {prefix} the {labels[j]}"
                checks = []
                arrays = [
                    [],
                    [n],
                    [n - 1, n, n + 1],
                    [n, n, n - 3, n + 4],
                    [-71, 0, 42, 42, n],
                    [n + 2, n + 1],
                    [n - 1, n - 2],
                    [n - 2, n + 3, n - 2, n + 8],
                ]
                arrays.extend(
                    [[n] + [rng.randint(-90, 90) for _ in range(10)] for _ in range(7)]
                )
                for values in arrays:
                    expected = reduce([fun[j](x) for x in values if tests[i](x, n)])
                    checks.append(f"assert solve({values!r}) == {expected!r}")
                yield prompt, checks


@torch.no_grad()
def predict(net, codec, prompts, limit=58):
    out = [""] * len(prompts)
    batches = {}
    for i, prompt in enumerate(prompts):
        q, ns = slots(prompt)
        ids = [1] + codec.encode(q) + [2]
        batches.setdefault(len(ids), []).append((i, ids, ns))
    for n, items in batches.items():
        ids = torch.tensor([x for _, x, _ in items])
        ended = torch.zeros(len(items), dtype=torch.bool)
        cache = [None] * len(net.blocks)
        for step in range(min(net.config["context"] - n, limit)):
            start = 0 if step == 0 else ids.size(1) - 1
            x = net.token(ids[:, start:]) + net.pos.weight[start : ids.size(1)]
            for l, block in enumerate(net.blocks):
                b, t, d = x.shape
                q, k, v = (
                    block.qkv(block.norm1(x))
                    .view(b, t, 3, d // 32, 32)
                    .permute(2, 0, 3, 1, 4)
                    .unbind(0)
                )
                if cache[l] is not None:
                    k = torch.cat((cache[l][0], k), dim=2)
                    v = torch.cat((cache[l][1], v), dim=2)
                cache[l] = k, v
                a = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=step == 0
                )
                x = x + block.proj(a.transpose(1, 2).reshape(b, t, d))
                h = block.norm2(x)
                e = block.up(h).relu()
                if block.mode != "dense":
                    e = block.combine(h, e)
                x = x + block.down(e)
            logits = net.head(net.norm(x[:, -1]))
            if step == 0:
                assert torch.allclose(logits, net(ids)[:, -1], atol=1e-4)
            nextid = logits.argmax(-1)
            ids = torch.cat([ids, nextid[:, None]], dim=1)
            ended |= nextid == 3
            if ended.all():
                break
        for (i, _, ns), seq in zip(items, ids[:, n:].tolist()):
            if 3 not in seq:
                continue
            try:
                out[i] = fill(codec.decode(seq[: seq.index(3)]), ns)
            except (IndexError, UnicodeError):
                pass
    return out


def measure(path, paraphrase=False):
    net, codec = load(path)
    tasks = list(suite(paraphrase))
    results = predict(net, codec, [q for q, _ in tasks])
    score_outputs(path, paraphrase, tasks, results)


def score_outputs(path, paraphrase, tasks, results):
    lib = preload()
    tr = {c for _, c in records()}
    report = []
    for (q, checks), code in zip(tasks, results, strict=True):
        status = execute(lib, code, {"test_list": checks, "test_setup_code": ""})
        report.append(
            {
                "prompt": q,
                "code": code,
                "status": status,
                "seen": code.replace("17", "@1@").replace("13", "@1@") in tr,
            }
        )
    score = {
        "passed": sum(r["status"] == "pass" for r in report),
        "unseen_passes": sum(r["status"] == "pass" and not r["seen"] for r in report),
        "total": len(report),
    }
    print(path, score, flush=True)
    path.with_name(
        path.name
        + ["-eval.json", "-paraphrase.json", "-transfer.json"][int(paraphrase)]
    ).write_text(json.dumps(dict(**score, results=report), indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    for p in sys.argv[1:]:
        measure(Path(p))
        measure(Path(p), True)
        measure(Path(p), 2)
