"""Train short causal Python spans on the v25 writer. No workflow IDs enter training."""

import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from paths26 import V25

# isort: split
from corpus import BANKS
from inference import open_writer
from train import export

from prompts import normalize


def examples():
    pairs = {}
    for family in BANKS:
        for stage, choices in enumerate(family):
            for q, expr in choices:
                # The model also has to emit indent, binding, function header and return.
                text, value = normalize(q)
                if value is not None:
                    if '"' + value + '"' in expr:
                        expr = expr.replace('"' + value + '"', '"@1@"')
                    else:
                        expr = expr.replace(value, "@1@")
                target = (
                    ("def transform(data):\n    " if stage == 0 else "")
                    + ("return " if stage == 4 else "v = ")
                    + expr
                    + ("\n" if stage == 4 else "\n    ")
                )
                if text in pairs and pairs[text] != target:
                    raise ValueError((q, target, pairs[text]))
                pairs[text] = target
    return sorted(pairs.items())


def fit(out, epochs=85, threads=5, base=None, polish=False):
    if polish and not base:
        raise ValueError("Provide a base checkpoint for consolidation")
    if epochs < 1:
        raise ValueError("Specify at least one update")
    torch.set_num_threads(threads)
    torch.manual_seed(2601)
    model, codec = open_writer(base or V25 / "writer")
    model.requires_grad_(False)
    for block in model.blocks[-2:]:
        block.requires_grad_(True)
    model.norm.requires_grad_(True)
    model.head.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=0.000045 if polish else 0.00022 if base else 0.00055,
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )
    pairs = examples()
    if base:
        from variants import expand

        pairs = expand(pairs)
    rows = [codec.row(q, c) for q, c in pairs]
    size = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([seq + [0] * (size - len(seq)) for seq, _ in rows])
    mask = (ids[:, 1:] != 0) & (
        torch.arange(size - 1)[None, :]
        >= torch.tensor([start for _, start in rows])[:, None]
    )
    with torch.no_grad():
        hidden = model.token(ids[:, :-1]) + model.pos.weight[: size - 1]
        for layer in model.blocks[:-2]:
            hidden = layer(hidden)
    gold = ids[:, 1:][mask]
    rng = torch.Generator().manual_seed(2602)
    print(
        "rows",
        len(rows),
        "targets",
        len(gold),
        "trainable",
        sum(p.numel() for p in params),
        "shape",
        hidden.shape,
        flush=True,
    )
    logs = []
    start = time.monotonic()
    for step in range(epochs):
        opt.zero_grad(set_to_none=True)
        ix = (
            torch.randperm(len(rows), generator=rng)[:48]
            if base and not polish
            else torch.arange(len(rows))
        )
        limit = int((ids[ix] != 0).sum(1).max()) - 1
        h = hidden[ix, :limit]
        active = mask[ix, :limit]
        gold = ids[ix, 1 : limit + 1][active]
        for layer in model.blocks[-2:]:
            h = layer(h)
        logits = model.head(model.norm(h[active]))
        loss = F.cross_entropy(logits, gold)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            err = int((logits.argmax(-1) != gold).sum())
            worst = float(logits.softmax(-1)[torch.arange(len(gold)), gold].min())
        if step % 5 == 0 or not err:
            print(
                step,
                round(loss.item(), 5),
                err,
                round(worst, 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        logs.append(
            {"step": step + 1, "loss": loss.item(), "errors": err, "minimum": worst}
        )
        if (not base or polish) and worst > 0.90 and not err:
            break
    export(model, codec, logs, out)
    print("exported", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=85)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--base", type=Path)
    p.add_argument(
        "--polish", action="store_true", help="Finish with low-rate full batches"
    )
    args = p.parse_args()
    fit(args.out, args.epochs, args.threads, args.base, args.polish)
