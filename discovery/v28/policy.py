"""Fit interacting experts on trace labels, then on sampled execution rewards."""

import json, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

N = 21


class Policy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Linear(dim, 128)
        self.links = nn.Parameter(torch.zeros(4, 4))
        self.out = nn.Linear(128, N)

    def mixing(self):
        return 0.5 * (self.links - 4 * torch.eye(4)).softmax(-1)

    def forward(self, x):
        h = self.up(x).relu().reshape(-1, 4, 32)
        return self.out((h + self.mixing() @ h).flatten(1))

    def save(self, name):
        data = dict(
            w=self.up.weight,
            b=self.up.bias,
            links=self.mixing(),
            out=self.out.weight,
            bias=self.out.bias,
        )
        Path(name).write_text(
            json.dumps(
                {k: v.detach().tolist() for k, v in data.items()}, separators=(",", ":")
            )
            + "\n"
        )


def train(path):
    torch.manual_seed(2811)
    torch.set_num_threads(1)
    with open(path) as f:
        rows = torch.tensor([json.loads(line) for line in f], dtype=torch.float32)
    x = rows[:, : -N - 1]
    y = rows[:, -N - 1].long()
    reward = rows[:, -N:]
    assert len(rows) == 48000 and x.shape[1] == 79
    model = Policy(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    stats = dict(
        states=len(rows),
        candidate_executions=reward.numel(),
        draws=0,
        updates=0,
        nonzero_advantage_groups=0,
        exact_draws=0,
        history=[],
    )
    for epoch in range(23):
        if epoch == 20:
            model.save("anchor.json")
            opt.param_groups[0]["lr"] = 0.0008
        hits = 0
        for idx in torch.randperm(len(rows)).split(256):
            z = model(x[idx])
            loss = F.cross_entropy(z, y[idx])
            if epoch >= 20:
                # Four actions sampled per state. Execution outcomes are cached, not new test cases.
                actions = torch.multinomial(z.detach().softmax(-1), 4, replacement=True)
                r = reward[idx].gather(1, actions)
                adv = r - r.mean(1, keepdim=True)
                loss = loss - (adv * z.log_softmax(-1).gather(1, actions)).mean()
                stats["draws"] += actions.numel()
                stats["exact_draws"] += int((r == 1).sum())
                stats["nonzero_advantage_groups"] += int(
                    (adv.abs().sum(1) > 1e-6).sum()
                )
                stats["updates"] += int(adv.abs().sum() > 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hits += int((z.argmax(1) == y[idx]).sum())
        stats["history"].append(round(hits / len(rows), 5))
    model.save("planner.json")
    Path("learning.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    train(sys.argv[1])
