"""Fixed reference outputs from the compressed weights, evaluated with PyTorch."""

from pack import read, restore
from transformer import Decoder, W, torch, np
from plan import load, get, gradients
import json
from pathlib import Path


@torch.no_grad()
def cases():
    d = read()
    m = restore(d["decoder"], Decoder())
    plan = restore(d["planner"], load("linked"))
    q, r, x, z, _ = get("test")
    rows = np.load(W / "valid.npy")
    out = []
    for i in (256, 300, 401, 505, 645, 770, 910, 1201, 1502, 1930):
        ids = torch.tensor(rows[i : i + 1, :48], dtype=torch.long)
        y = m(ids)[0, -1]
        t = y.topk(10)
        a = plan(q[i : i + 1], r[i : i + 1], x[i : i + 1], z[i : i + 1])[0] - plan.prior
        out.append(
            dict(
                ids=ids[0].tolist(),
                indices=t.indices.tolist(),
                logits=t.values.tolist(),
                peers=r[i].tolist(),
                topic=a[1:].tolist(),
            )
        )
    Path("fixtures.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    gradients()
    cases()
