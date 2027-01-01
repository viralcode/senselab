"""Capacity pilots with streamed SGD gradients, or launch the restartable AdamW trainer."""

import json, math, argparse
from pathlib import Path
import torch
import repositories
from network import Network
from stream import Stream
import engine

DIMS = {"100M": (768, 14), "500M": (1280, 25), "1B": (1664, 30)}


def smoke(folder, name, n):
    torch.manual_seed(28)
    torch.set_num_threads(2)
    stream = Stream(folder, 64, 28)
    d, layers = DIMS[name]
    # Materialize one copy of the parameters even during block construction.
    with torch.device("meta"):
        model = Network(len(stream.codec.words), d, layers)
    model.to_empty(device="cpu")
    with torch.no_grad():
        model.apply(model.init)
        for m in model.modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.reset_parameters()
        for b in model.blocks:
            b.links.zero_()
            b.route.weight.zero_()
            for p in (b.proj, b.down):
                torch.nn.init.normal_(p.weight, std=0.03 / math.sqrt(layers))
        for m in model.modules():
            if (
                isinstance(m, (torch.nn.Linear, torch.nn.Embedding))
                and m.weight.shape[1] >= d
            ):
                m.weight.mul_(128**0.5 / d**0.5)

    # No weight sharing here. Each hook runs after all uses of a leaf.
    def step(p):
        p.add_(p.grad, alpha=-0.001)
        p.grad = None

    for p in model.parameters():
        p.register_post_accumulate_grad_hook(torch.no_grad()(step))
    result = dict(
        parameters=sum(p.numel() for p in model.parameters()),
        width=d,
        layers=layers,
        steps=n,
        losses=[],
        targets=0,
        slots=0,
    )
    cur = 0
    for i in range(n):
        while True:
            x, y = stream.batch(cur, 1, torch.device("cpu"))
            cur += 1
            mask = y.ne(-100)
            if int(mask.sum()) >= 24:
                break

        def loss():
            return torch.nn.functional.cross_entropy(model(x, mask), y[mask])

        before = loss()
        before.backward()
        with torch.no_grad():
            after = loss()
        if not torch.isfinite(after):
            raise ValueError("Nonfinite loss")
        result["losses"].append(
            dict(before=before.item(), same_batch_after=after.item())
        )
        result["targets"] += int(mask.sum())
        result["slots"] += x.numel()
        print(name, i, result["losses"][-1], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", choices=DIMS)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", type=int, default=0)
    a, extra = p.parse_known_args()
    if a.smoke:
        if extra or a.smoke < 1:
            p.error("Unexpected pilot options")
        res = smoke(a.data, a.size, a.smoke)
        a.out.write_text(json.dumps(res, indent=2) + "\n")
    else:
        d, layers = DIMS[a.size]
        engine.train(
            engine.parser().parse_args(
                [
                    str(a.data),
                    str(a.out),
                    *extra,
                    "--width",
                    str(d),
                    "--layers",
                    str(layers),
                ]
            )
        )
