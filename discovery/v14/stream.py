"""Additional blind stream. Split and fit before the process reads labels."""

from benchmark import W, HERE, np, json, torch, ari
from learner import geometry, targets, fit, cos, partition


def collect():
    raw = json.loads((W / "blind.json").read_text())
    seen = set()
    order = []
    for i, s in enumerate(raw):
        val = " ".join(s.lower().split())
        if val not in seen:
            seen.add(val)
            order.append(i)
    # The upstream split is already shuffled. Use disjoint blocks of 64, including
    # 48 observations and the next 16 queries, even if a relation is entirely absent.
    blocks = np.array(order[: len(order) // 64 * 64]).reshape(-1, 64)
    a, b = [
        torch.from_numpy(np.load(W / ("blind." + s + ".npy")))
        for s in ["mini", "project"]
    ]
    observations = {}
    for batch in np.array_split(blocks, 8):
        sa, sb = a[batch[:, :48]], b[batch[:, :48]]
        space = geometry(sa, sb)
        u, v, z = space(sa, sb)
        graph = targets(u, v)
        learned = {
            k: fit(z, graph, k) for k in ["fixed", "smooth", "reciprocal", "stop"]
        }
        qa, qb = a[batch[:, 48:]], b[batch[:, 48:]]
        qu, qv, qz = space(qa, qb)
        for method, (states, q) in {
            "mini": (sa, qa),
            "centered_mini": (u, qu),
            **{m: (h, qz) for m, h in learned.items()},
        }.items():
            clusters = [partition(s) for s in cos(states, states).numpy()]
            ids = cos(q, states).argmax(-1).numpy()
            observations.setdefault(method, []).extend(zip(clusters, ids))
    return blocks, observations


if __name__ == "__main__":
    torch.set_num_threads(2)
    blocks, predictions = collect()
    labels = np.array(json.loads((W / "score-only.json").read_text()))[blocks]
    out = dict(
        blocks=len(blocks),
        query_count=len(blocks) * 16,
        absent_queries=sum(int((~np.isin(y[48:], y[:48])).sum()) for y in labels),
    )
    scores = {}
    for name, preds in predictions.items():
        measures = []
        for y, (groups, idx) in zip(labels, preds):
            nums = np.unique(y, return_inverse=True)[1]
            measures.append(
                [ari(nums[:48], groups), (y[idx] == y[48:]).mean(), len(set(groups))]
            )
        scores[name] = np.array(measures)
        out[name] = np.mean(measures, axis=0).tolist()
    d = scores["reciprocal"] - scores["smooth"]
    r = np.random.default_rng(129)
    out["paired_interval_vs_smoothing"] = np.quantile(
        d[r.integers(len(d), size=(2000, len(d)))].mean(1), [0.025, 0.975], axis=0
    ).tolist()
    print(out)
    (HERE / "stream.json").write_text(json.dumps(out, indent=2) + "\n")
