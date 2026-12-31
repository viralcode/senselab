"""Ensure the portable JavaScript really computes the same similarities and groups."""

from benchmark import HERE, W, np, json, torch, episodes
from learner import geometry, targets, fit, cos, partition
import subprocess

js = """
const model=require('./engine.js');
const sets=JSON.parse(require('fs').readFileSync('../work/demo.json','utf8'));
console.log(JSON.stringify(sets.map(e=>{
 const x=e.items.map(t=>Float64Array.from(new Float32Array(Uint8Array.from(Buffer.from(t[2],'base64')).buffer)));
 const m=model(x.slice(0,e.n));
 return {groups:m.groups,scores:x.slice(e.n).map(m.rank)};
})));
"""
out = json.loads(subprocess.check_output(["node", "-e", js], cwd=HERE))
A, B = [
    torch.from_numpy(np.load(W / ("blind." + k + ".npy"))) for k in ["mini", "project"]
]
subset = [e for e in episodes(False) if e["seed"] == 12 and e["draw"] < 6]
assert len(out) == len(subset) == 18
maxerr = 0
hits = 0
diff = []
for i, (e, data) in enumerate(zip(subset, out)):
    a, b = A[e["ids"]][None], B[e["ids"]][None]
    transform = geometry(a, b)
    u, v, x = transform(a, b)
    p = targets(u, v)
    q = transform(A[e["q"]][None], B[e["q"]][None])[2]
    for mode in ["fixed", "smooth", "reciprocal"]:
        state = fit(x, p, mode)
        labels = partition(cos(state, state)[0].numpy())
        assert sorted(sorted(row) for row in data["groups"][mode]) == sorted(
            np.flatnonzero(labels == l).tolist() for l in set(labels)
        )
        scores = cos(q, state)[0].numpy()
        actual = np.array([s[mode] for s in data["scores"]])
        maxerr = max(maxerr, abs(scores - actual).max())
        assert np.array_equal(scores.argmax(1), actual.argmax(1))
        hits += len(actual)
    for j, r in enumerate(data["scores"]):
        match = lambda m: e["sy"][np.argmax(r[m])] == j
        if match("smooth") != match("reciprocal"):
            diff.append([i + 1, j + 1, match("reciprocal")])
assert maxerr < 1e-5
print("matched rankings", hits, "max error", maxerr, "disagreements", diff)
