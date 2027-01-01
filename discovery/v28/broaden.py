"""Further instruction training on human exercises mixed with generated workflows."""

import json, random, re
from pathlib import Path
from instructions import instructions, combos
from direct import ROOT, open_writer, torch
from train import export
from torch.nn import functional as F


def exercises():
    for item in json.loads((ROOT.parent / "v22" / "training.json").read_text()):
        if not 601 <= item["id"] <= 974:
            raise ValueError("Only MBPP training records may enter tuning")
        q = item["question"]
        yield q, item["code"]
        yield re.sub(
            "^write a (python )?function (to |that )?", "", q, flags=re.I
        ).rstrip("."), item["code"]


def paraphrases():
    yield from instructions()
    for q, c, _ in combos(False):
        for pre in [
            "can you ",
            "could you ",
            "i need you to ",
            "please help me ",
            "i want to ",
            "let us ",
            "give me a function to ",
        ]:
            yield pre + q, c


def train():
    torch.set_num_threads(2)
    torch.manual_seed(2857)
    rng = random.Random(2857)
    net, codec = open_writer(ROOT / "direct")
    net.train()
    real = [codec.row(*p) for p in exercises()]
    real = sorted([r for r in real if len(r[0]) <= 192], key=lambda r: len(r[0]))
    common = [codec.row(*p) for p in paraphrases()]
    print("real pairs", len(real), "generated", len(common))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007, betas=(0.9, 0.97))
    history = []
    for step in range(460):
        if step == 365:
            opt.param_groups[0]["lr"] = 0.0002
        if step % 3 == 0:
            batch = rng.choices(common, k=10)
        else:
            start = rng.randrange(len(real)) // 48 * 48
            batch = rng.choices(real[start : start + 48], k=8)
        width = max(len(t) for t, _ in batch)
        x = torch.tensor([t + [0] * (width - len(t)) for t, _ in batch])
        y = x[:, 1:]
        mask = y.ne(0) & (
            torch.arange(width - 1)[None, :]
            >= torch.tensor([s for _, s in batch])[:, None]
        )
        loss = F.cross_entropy(net(x[:, :-1], mask), y[mask])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 80 == 0 or step == 459:
            history.append(
                dict(
                    step=step + 1,
                    loss=loss.item(),
                    source="workflow" if step % 3 == 0 else "exercise",
                )
            )
            print(history[-1], flush=True)
    export(net, codec, history, ROOT / "mixed")


if __name__ == "__main__":
    train()
