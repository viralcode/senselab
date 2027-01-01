"""A paired data-efficiency check. Both networks see the same examples and batch order."""

from pathlib import Path
import json, sys
import numpy as np
import torch
from torch.nn import functional as F
import repositories
from model import Sense
from stream import Stream


def pack(rows, length=96):
    x = torch.zeros(len(rows), length + 1, dtype=torch.long)
    y = torch.full((len(rows), length), -100, dtype=torch.long)
    for i, (tokens, start) in enumerate(rows):
        a = torch.tensor(list(tokens)[: length + 1], dtype=torch.long)
        x[i, : len(a)] = a
        y[i, start : len(a) - 1] = a[start + 1 :]
    return x[:, :-1], y


@torch.no_grad()
def measure(model, data):
    loss = total = correct = 0
    for x, y in zip(*[v.split(16) for v in data]):
        mask = y != -100
        logits = model(x, mask)
        loss += F.cross_entropy(logits, y[mask], reduction="sum").item()
        correct += int((logits.argmax(-1) == y[mask]).sum())
        total += int(mask.sum())
    return dict(targets=total, loss=loss / total, accuracy=correct / total)


def compare(folder):
    torch.set_num_threads(1)
    s = Stream(folder, 96, 1)
    ids, idx = s.blocks[0]
    rows = []
    for (offset, start), (end, _) in zip(idx, idx[1:]):
        if start >= 72:
            continue
        tokens = ids[offset:end]
        if s.codec.decode(tokens[1:start]).count(" then ") >= 4:
            continue
        rows.append((tokens, start))
        if len(rows) == 1000:
            break
    assert len(rows) == 1000
    test = [s.codec.row(*r) for r in json.loads((folder / "heldout.json").read_text())]
    evaluation = pack([t for t in test if t[1] < 72][:256])
    results = []
    for count in [100, 1000]:
        train = pack(rows[:count])
        for seed in [41, 42, 43]:
            torch.manual_seed(seed)
            dense = Sense(len(s.codec.words), 64, 2, 96, "dense")
            connected = Sense(len(s.codec.words), 64, 2, 96, "connected")
            connected.load_state_dict(dense.state_dict(), strict=False)
            batches = [b for _ in range(3) for b in torch.randperm(count).split(16)]
            for model in [dense, connected]:
                opt = torch.optim.AdamW(model.parameters(), lr=0.002)
                for b in batches:
                    x, y = [v[b] for v in train]
                    mask = y != -100
                    loss = F.cross_entropy(model(x, mask), y[mask])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                row = dict(
                    train=count,
                    seed=seed,
                    mode=model.config["mode"],
                    parameters=sum(p.numel() for p in model.parameters()),
                    **measure(model, evaluation)
                )
                results.append(row)
                print(row, flush=True)
    Path("control.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
