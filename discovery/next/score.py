"""Score fixed models. Labels are accessed here only, never in the training scripts."""

from baseline import unpack, Memory, torch, W, np, json, Path
from span import data, Pointers
from peer import Refine
from train import inputs
from scipy.sparse import csr_matrix

out = {}
x, t, y = data("blind")
y = y.numpy().reshape(-1, 2, 2)
a = np.array(json.load(open(W / "pairs.json")))
rank = json.load(open(W / "ranks.json"))
b = np.array([r[0][0] for r in rank])
margin = np.array([r[0][1] - r[1][1] for r in rank])
labels = np.array(json.load(open(W / "score-only.json")))
n = len(labels)


def exact(a):
    return (a == y).all((1, 2))


for name, m in [("old", a), ("new", b)]:
    out[name] = {
        "ordered": int(exact(m).sum()),
        "either": int((exact(m) | exact(m[:, ::-1])).sum()),
        "head": int((m[:, 0] == y[:, 0]).all(1).sum()),
        "tail": int((m[:, 1] == y[:, 1]).all(1).sum()),
    }
out["top5"] = sum(
    any(np.array_equal(p, ans) for p, s in row) for row, ans in zip(rank, y)
)
out["by_margin"] = {
    str(f): [int((margin >= f).sum()), int((exact(b) & (margin >= f)).sum())]
    for f in [0.5, 1, 2, 3, 4]
}
rng = np.random.default_rng(501)
gain = exact(b).astype(int) - exact(a)
out["gain_CI"] = np.quantile(
    [rng.choice(gain, n).mean() for _ in range(2000)], [0.025, 0.975]
).tolist()
out["n"] = n
# Fresh within-episode neighbors only. No transductive access to other episodes.
pools = np.stack([np.flatnonzero(labels == l) for l in np.unique(labels)])
episodes = []
for _ in range(2000):
    classes = rng.choice(len(pools), 5, replace=False)
    episode = np.array([rng.choice(pools[c], 6, replace=False) for c in classes])
    episodes.append(episode)
eps = np.stack(episodes)
base = unpack("encoder", Memory(True))
refine = unpack("next/refine", Refine())


@torch.no_grad()
def evaluate(split, correct):
    dt = inputs(split)
    ids, val, r, s = dt
    z = base.infer(dt)
    q = refine(z, z[r], s)
    bow = csr_matrix(
        (
            val.numpy().copy().flatten(),
            ids.numpy().copy().flatten(),
            np.arange(0, 64 * (n + 1), 64),
        ),
        shape=(n, 16384),
    )
    bow.eliminate_zeros()
    result = {}
    for name, h in [("released", z), ("refined", q), ("words", None)]:
        nearest = []
        for u in range(0, n, 512):
            sim = (
                (h[u : u + 512] @ h.T).numpy()
                if h is not None
                else (bow[u : u + 512] @ bow.T).toarray()
            )
            sim[np.arange(len(sim)), u + np.arange(len(sim))] = -np.inf
            nearest.extend(sim.argmax(1))
        hit = labels[nearest] == labels
        result[name] = [
            int(hit.sum()),
            int((hit & correct).sum()),
            int((hit & correct & correct[nearest]).sum()),
        ]
    local = base.local(ids, val)
    for k in [1, 5]:
        # Five-way, one query for class 0. Randomized class order, ties get fractional credit.
        records = eps[:, :, 1 : k + 1].reshape(len(eps), -1)
        idx = np.column_stack([eps[:, 0, 0], records])
        scores = {"released": [], "refined": [], "words": []}
        for subset in np.array_split(idx, 40):
            l = torch.tensor(subset)
            m = l.shape[1]
            word = np.stack([(bow[row] @ bow[row].T).toarray() for row in subset])
            scores["words"].append(torch.tensor(word[:, 0, 1:]))
            sim = torch.tensor(word).masked_fill(torch.eye(m, dtype=torch.bool), -1.0)
            weights, pos = sim.topk(5, dim=2)
            peer = l[torch.arange(len(l))[:, None, None], pos].flatten(0, 1)
            weights = weights.flatten(0, 1)
            v = base.out(local[l.flatten()], local[peer], weights)
            vv = v.view(len(l), m, -1)
            pv = vv[torch.arange(len(l))[:, None, None], pos].flatten(0, 1)
            f = refine(v, pv, weights).view(len(l), m, -1)
            for name, H in [("released", vv), ("refined", f)]:
                scores[name].append((H[:, 0:1] * H[:, 1:]).sum(2))
        for name, parts in scores.items():
            logits = torch.cat(parts).reshape(len(idx), 5, k).mean(2)
            best = logits == logits.amax(1, keepdim=True)
            result[name + str(k)] = float((best[:, 0] / best.sum(1)).mean())
    return result


print(out, flush=True)
for name, correct in [
    ("auto", exact(a)),
    ("new", exact(b)),
    ("blind", np.ones(n, bool)),
]:
    out[name + "_retrieval"] = evaluate(name, correct)
    print(name, out[name + "_retrieval"], flush=True)
Path("next/results.json").write_text(json.dumps(out, indent=2) + "\n")
