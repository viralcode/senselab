"""Learn one shared update network on all active name-object slots using only state targets."""

import time
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def get(s):
    return torch.from_numpy(np.fromfile("work/" + s + ".raw", np.uint8))


n, t, s, c = 60000, 8, 8, 17
x = get("X").view(n, t, s, -1)
edges = get("edges").long().view(n, t, s)
labels = get("labels").long().view(n, t, s)
colors = get("color").long().view(n, t)


def infer(net, b, link):
    gate = net(x[b].float()).softmax(-1)
    blank = F.one_hot(torch.zeros(len(b), s, dtype=torch.long), c).float()
    write = F.one_hot(colors[b], c).float()
    state = blank
    states = []
    routing = edges[b]
    for i in range(t):
        p = gate[:, i]
        other = (
            torch.cat([blank[:, :1], state], dim=1).gather(
                1, routing[:, i, :, None].expand(-1, -1, c)
            )
            if link
            else blank
        )
        state = (
            p[:, :, 0:1] * state
            + p[:, :, 1:2] * blank
            + p[:, :, 2:3] * write[:, i, None]
            + p[:, :, 3:4] * other
        )
        states.append(state)
    return torch.stack(states, dim=1), gate


def fit(link):
    torch.manual_seed(813)
    net = nn.Sequential(nn.Linear(x.size(-1), 32), nn.Tanh(), nn.Linear(32, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=0.016, weight_decay=0.0005)
    start = time.time()
    for epoch in range(5):
        score = 0
        count = 0
        for b in torch.randperm(n).split(384):
            probs, _ = infer(net, b, link)
            y = labels[b]
            loss = -torch.log(probs.gather(-1, y.unsqueeze(-1)) + 1e-12).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            score += float(loss.detach()) * len(b)
            count += int((probs.detach().argmax(-1) == y).sum())
        print(
            "linked" if link else "isolated",
            epoch + 1,
            "nll",
            round(score / n, 6),
            "training accuracy",
            round(count / (n * t * s), 6),
            "seconds",
            round(time.time() - start, 2),
            flush=True,
        )
    return {k: v.tolist() for k, v in net.state_dict().items()}, net


linked, net = fit(True)
isolated, _ = fit(False)
Path("graph.js").write_text(
    "globalThis.eventWeights="
    + json.dumps(dict(linked=linked, isolated=isolated), separators=(",", ":"))
    + ";\n"
)
# Differentiate a recipient's probability through an earlier sender state.
p, g = infer(net, torch.arange(100), True)
for b in range(100):
    for i in range(1, t):
        move = (g[b, i, :, 3] > 0.9) & (labels[b, i] > 0)
        if not move.any():
            continue
        r = int(move.nonzero()[0])
        a = int(edges[b, i, r]) - 1
        assert a >= 0 and (a ^ 1) != r
        grad = torch.autograd.grad(p[b, i, r, labels[b, i, r]], g)[0]
        print(
            "Transfer derivative w.r.t. previous gate, sender",
            grad[b, i - 1, a].norm().item(),
            "unrelated",
            grad[b, i - 1, (a ^ 1)].norm().item(),
        )
        assert grad[b, i - 1, a].norm() > 0 and grad[b, i - 1, (a ^ 1)].norm() == 0
        path = Path("parity.json")
        path.write_text(
            json.dumps(p[:3].detach().tolist(), separators=(",", ":")) + "\n"
        )
        raise SystemExit
raise ValueError("No transfer path found")
