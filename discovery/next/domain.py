"""Run full-pipeline retrieval on seed 125 queries only, excluding feedback."""

from baseline import unpack, Memory, torch, W, np, json, Path
from feedback import Pointers, predict, data
from train import inputs
from scipy.sparse import csr_matrix
import subprocess

x, _, y = data("blind")
q = torch.load(W / "query.pt", weights_only=True)
spans = predict(unpack("next/adapted", Pointers()), x[q])
rows = json.load(open(W / "blind.tokens.json"))
labels = np.asarray(json.load(open(W / "score-only.json")))[q.numpy()]
results = {}
for name, pairs in [
    (
        "base",
        torch.tensor([r[0][0] for r in json.load(open(W / "ranks.json"))]).reshape(
            -1, 4
        )[q],
    ),
    ("adapted", spans),
]:
    texts = []
    for i, (a, b, c, d) in zip(q, pairs.tolist()):
        t = rows[i].copy()
        t[a : b + 1] = ["@first@"] + [""] * (b - a)
        t[c : d + 1] = ["@second@"] + [""] * (d - c)
        texts.append(" ".join(t))
    Path("work/domain.json").write_text(json.dumps(texts))
    subprocess.run(["node", "next/context.cjs", "domain"], check=True)
    dt = inputs("domain")
    n = len(q)
    v = unpack("encoder", Memory(True)).infer(dt)
    bow = csr_matrix(
        (
            dt[1].numpy().copy().flatten(),
            dt[0].numpy().copy().flatten(),
            np.arange(0, 64 * (n + 1), 64),
        ),
        shape=(n, 16384),
    )
    bow.eliminate_zeros()
    exact = (pairs == y[q]).all(1).numpy()
    results[name] = {"n": n, "exact": int(exact.sum())}
    for kind, h in [("connected", v), ("words", None)]:
        nn = []
        for i in range(0, n, 512):
            sim = (
                (h[i : i + 512] @ h.T).numpy()
                if h is not None
                else (bow[i : i + 512] @ bow.T).toarray()
            )
            sim[np.arange(len(sim)), i + np.arange(len(sim))] = -np.inf
            nn.extend(sim.argmax(1))
        hit = labels == labels[nn]
        results[name][kind] = [
            int(hit.sum()),
            int((hit & exact).sum()),
            int((hit & exact & exact[nn]).sum()),
        ]
    print(results[name], flush=True)
Path("next/domain.json").write_text(json.dumps(results, indent=2) + "\n")
