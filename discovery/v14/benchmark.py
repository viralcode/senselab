"""The sampler and scorer hold the class IDs. The model receives two feature matrices."""

from pathlib import Path
import json, random, re, time
from collections import defaultdict
import numpy as np
import torch
from learner import geometry, targets, fit, cos, partition

HERE = Path(__file__).resolve().parent
W = HERE.parent / "work"
SEEDS = (12, 41, 83)
MODES = ("fixed", "smooth", "stop", "shuffled", "reciprocal")


def episodes(strict):
    texts = json.loads((W / "blind.json").read_text())
    labels = json.loads((W / "score-only.json").read_text())
    pools = defaultdict(list)
    phrases = {}
    seen = set()
    for i, (s, label) in enumerate(zip(texts, labels)):
        normalized = " ".join(s.casefold().split())
        if normalized in seen:
            continue
        seen.add(normalized)
        pools[label].append(i)
        phrases[i] = re.split(r"@first@|@second@", normalized)[1].strip()
    for seed in SEEDS:
        rng = random.Random(seed)
        for avg in [2, 3, 5]:
            for draw in range(200):
                k = rng.randint(3, 8)
                keys = rng.sample(sorted(pools), k)
                sizes = [avg] * k
                for j in range(rng.randint(1, k // 2)):
                    sizes[j] += 1
                    sizes[k - 1 - j] -= 1
                support = []
                for label, n in zip(keys, sizes):
                    support.extend(rng.sample(pools[label], n))
                rng.shuffle(support)
                forbidden = set(support)
                blocked = {phrases[i] for i in support} if strict else set()
                queries = []
                for label in keys:
                    for attempt in range(1000):
                        q = rng.choice(pools[label])
                        if q not in forbidden and phrases[q] not in blocked:
                            break
                    else:
                        raise RuntimeError("Cannot sample query")
                    queries.append(q)
                yield dict(
                    seed=seed,
                    avg=avg,
                    k=k,
                    draw=draw,
                    ids=support,
                    q=queries,
                    sy=[keys.index(labels[i]) for i in support],
                    qy=list(range(k)),
                )


def ari(y, z):
    # Pair-count form of adjusted Rand index.
    def same_pairs(t):
        n = np.bincount(t)
        return (n * (n - 1)).sum() / 2

    a, b = same_pairs(y), same_pairs(z)
    c = same_pairs(y * (len(y) + 1) + z)
    expected = a * b / (len(y) * (len(y) - 1) / 2)
    den = (a + b) / 2 - expected
    return (c - expected) / den if den else 1.0


def evaluate(A, B, strict):
    batches = defaultdict(list)
    for e in episodes(strict):
        batches[e["avg"], e["k"]].append(e)
    allrows = []
    for group in batches.values():
        for start in range(0, len(group), 48):
            rows = group[start : start + 48]
            ids = torch.tensor([e["ids"] for e in rows])
            a, b = A[ids], B[ids]
            transform = geometry(a, b)
            u, v, x = transform(a, b)
            p = targets(u, v)
            states = {mode: fit(x, p, mode) for mode in MODES}
            # Only now expose the queries, with all weights and partitions fixed by support.
            qs = torch.tensor([e["q"] for e in rows])
            qa, qb = A[qs], B[qs]
            qu, qv, qx = transform(qa, qb)
            models = {
                "mini": (a, qa),
                "project": (b, qb),
                "centered_mini": (u, qu),
                **{mode: (z, qx) for mode, z in states.items()},
            }
            batch = [
                dict(seed=r["seed"], avg=r["avg"], k=r["k"], draw=r["draw"])
                for r in rows
            ]
            for name, (z, query) in models.items():
                scores = cos(z, z).numpy()
                ranks = cos(query, z).argmax(-1).numpy()
                for row, out, s, ix in zip(rows, batch, scores, ranks):
                    sy = np.array(row["sy"])
                    parts = partition(s)
                    out[name] = [
                        float(ari(sy, parts)),
                        float(np.mean(sy[ix] == row["qy"])),
                        len(set(parts)),
                    ]
            allrows.extend(batch)
    return sorted(allrows, key=lambda x: (x["seed"], x["avg"], x["draw"]))


def summarize(rows):
    methods = list(rows[0])[4:]
    x = np.array([[r[m] for m in methods] for r in rows])

    def means(mat):
        return {m: np.round(v, 6).tolist() for m, v in zip(methods, mat.mean(0))}

    def diff(a, b):
        d = x[:, methods.index(a), :2] - x[:, methods.index(b), :2]
        rng = np.random.default_rng(900)
        draws = np.vstack(
            [d[rng.integers(len(d), size=(100, len(d)))].mean(1) for _ in range(20)]
        )
        return np.round(
            np.vstack((d.mean(0), np.quantile(draws, [0.025, 0.975], axis=0))), 6
        ).tolist()

    return dict(
        draws=len(rows),
        true_groups=np.mean([r["k"] for r in rows]),
        overall=means(x),
        by_size={avg: means(x[[r["avg"] == avg for r in rows]]) for avg in [2, 3, 5]},
        by_seed={s: means(x[[r["seed"] == s for r in rows]]) for s in SEEDS},
        paired={m: diff("reciprocal", m) for m in methods if m != "reciprocal"},
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    A, B = [
        torch.from_numpy(np.load(W / ("blind." + s + ".npy")))
        for s in ["mini", "project"]
    ]
    out = {}
    for strict in [False, True]:
        start = time.time()
        rows = evaluate(A, B, strict)
        name = "different_phrase" if strict else "standard"
        out[name] = summarize(rows)
        (W / (name + ".draws.json")).write_text(json.dumps(rows))
        print(name, out[name]["overall"], round(time.time() - start, 1), flush=True)
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
