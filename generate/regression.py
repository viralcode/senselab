"""Validate the frozen split, held-out targets, and connected network changes."""

import numpy as np

with np.load("tokens.npz") as tokens, np.load("../readings/audit.npz") as ref:
    tr, te = tokens["tr"], tokens["te"]
    x, y = tokens["train"], tokens["test"]
    assert not set(tr).intersection(te) and np.array_equal(te, ref["test"])
    assert x.shape == (57816, 64) and y.shape == (14480, 64)
    assert x.max() < 12288 and y.max() < 12288
    print("Training targets:", len(x) * 63, "test targets:", len(y) * 63)
with np.load("controls.npz") as a:
    assert np.isfinite(a["linked_local"]).all()
    for name in ("local", "shared", "bias"):
        assert not np.array_equal(a["linked_" + name], a["isolated_" + name])
with np.load("base.npz") as d:
    p = sum(d[k].size for k in d.files)
print(
    "Base parameters:", p, "linked gate parameters:", 57816 * 32 + 33, "total:", p + 57816 * 32 + 33
)
with np.load("scores.npz") as s:
    assert np.array_equal(s["test_rows"], te)
    assert all(np.isfinite(v).all() for v in s.values())
    for mode in ["base", "fixed", "shared", "isolated", "linked", "disconnect"]:
        print(
            mode,
            "nll",
            s[mode].mean(dtype="d"),
            "midpoint hits",
            int(sum(s["prediction_" + mode] == y[:, 32])),
        )
