"""Learn operator membership from sets of demonstrations with linked experience heads."""

import json, subprocess
from pathlib import Path
import torch
from torch import nn
import numpy as np

R = Path(__file__).resolve().parent
W = R.parent / "work/v19"
subprocess.run(["node", str(R / "episodes.js")], check=True)
meta = json.loads((W / "meta.json").read_text())
torch.manual_seed(1902)
torch.set_num_threads(3)
d, m, t = meta["d"], meta["m"], meta["t"]
a = torch.from_numpy(np.fromfile(W / "episodes.bin", dtype=np.float32)).reshape(
    -1, meta["width"]
)
x, y = a[:, : d * m].reshape(-1, m, d), a[:, d * m :]


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(d, 64)
        self.middle = nn.Linear(64, 64)
        self.head = nn.Linear(64, t)
        self.gate = nn.Parameter(torch.zeros(t, t))

    def forward(self, u):
        v = self.input(u).relu()
        peers = (v.sum(dim=1, keepdim=True) - v) / (u.shape[1] - 1)
        hidden = self.middle(v + peers * 0.35).relu().mean(1)
        z = self.head(hidden)
        return z + torch.tanh(z) @ self.gate


model = Guide()
opt = torch.optim.AdamW(model.parameters(), lr=0.004)
history = []
for e in range(24):
    loss_total = 0
    for b in torch.randperm(len(x)).split(384):
        take = int(torch.randint(3, m + 1, (1,)))
        out = model(x[b, :take])
        loss = nn.functional.binary_cross_entropy_with_logits(out, y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_total += loss.item() * len(b)
    history.append(round(loss_total / len(x), 6))
    if e % 4 == 3:
        print(e, history[-1], flush=True)
meta.update(loss=history, parameters=sum(p.numel() for p in model.parameters()))
print(meta)
(R / "guide.json").write_text(
    json.dumps(
        dict(
            meta=meta,
            params={
                k: v.detach().numpy().astype(float).round(6).tolist()
                for k, v in model.state_dict().items()
            },
        ),
        separators=(",", ":"),
    )
)
