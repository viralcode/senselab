"""Learn single-column transitions, including the emitted digit and the next carry."""

import json, torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


def transitions():
    for op in range(3):
        for a in range(10):
            for b in range(10):
                for c in range([2, 2, 9][op]):
                    value = [a + b + c, a - b - c, a * b + c][op]
                    yield (op, a, b, c, value % 10, abs(value // 10))


def learn():
    torch.manual_seed(1801)
    torch.set_num_threads(2)
    raw = torch.tensor(list(transitions()))
    x = torch.cat(
        [F.one_hot(v, k) for v, k in zip(raw.T, [3, 10, 10, 10])], dim=1
    ).float()
    y = raw[:, 4:]
    model = nn.Sequential(
        nn.Linear(33, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 20),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.012)
    for step in range(1200):
        out = model(x).view(-1, 2, 10)
        loss = F.cross_entropy(out.flatten(0, 1), y.flatten())
        top = out.topk(2, -1)
        correct = int((out.argmax(2) == y).all(1).sum())
        margin = float((top.values[:, :, 0] - top.values[:, :, 1]).min().detach())
        if step % 50 == 0:
            print(step, correct, loss.item(), margin)
        if correct == len(x) and margin > 4:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert correct == len(x)
    data = dict(
        steps=step,
        transitions=len(x),
        correct=correct,
        loss=loss.item(),
        min_margin=margin,
    )
    print(data)
    (ROOT / "digits.json").write_text(
        json.dumps(
            dict(
                metrics=data,
                weights={
                    k: v.detach().numpy().round(6).tolist()
                    for k, v in model.state_dict().items()
                },
            ),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    learn()
