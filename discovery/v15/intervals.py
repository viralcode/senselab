"""Paired differences. Resample entire seeds with all seven worlds kept together."""

import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rows = json.loads((root.parent / "work/policy-runs.json").read_text())
rng = np.random.default_rng(743)
out = {}
for field in ["sums", "hits"]:

    def arr(method):
        return (
            np.array([r[field] for r in rows if r["method"] == method])
            .reshape(30, 7, 5)
            .mean(1)
        )

    a = arr("curious")[:, 3]
    control = {
        "single": arr("curious")[:, 0],
        "full": arr("curious")[:, 2],
        "guard_no_growth": arr("curious")[:, 4],
        "random": arr("random")[:, 3],
        "learned": arr("learned")[:, 3],
    }
    out[field] = {}
    for k, b in control.items():
        delta = a - b
        boot = delta[rng.integers(0, 30, size=(4000, 30))].mean(1)
        out[field][k] = [delta.mean(), *np.quantile(boot, [0.025, 0.975])]
(root / "intervals.json").write_text(json.dumps(out, indent=2) + "\n")
print(out)
