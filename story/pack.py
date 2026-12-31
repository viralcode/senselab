"""Quantize all large matrices row by row. Each step also supports a clean unpack."""

import argparse
import base64
import json
from pathlib import Path
from transformer import W, Decoder, torch, np


def array(a):
    a = np.ascontiguousarray(a)
    return [a.dtype.str, list(a.shape), base64.b64encode(a).decode()]


def pack(a):
    if a.ndim < 2:
        return [array(a)]
    scale = np.maximum(np.abs(a).max(-1, keepdims=True) / 127, 1e-12).astype("<f4")
    return [array(np.rint(a / scale).astype("i1")), array(scale)]


def unpack(p):
    def get(dtype, shape, raw):
        return np.frombuffer(base64.b64decode(raw), dtype).copy().reshape(shape)

    a = get(*p[0])
    return a * get(*p[1]) if len(p) > 1 else a


def save(step):
    d = Decoder()
    d.load_state_dict(
        {k: torch.tensor(v) for k, v in np.load(W / f"tuned{step}.npz").items()},
        strict=False,
    )
    model = {k: pack(v.numpy()) for k, v in d.state_dict().items()}
    plan = {k: pack(v) for k, v in np.load(W / "linked.npz").items()}
    # Preserve scalars as length-one arrays for JavaScript.
    meta = json.load(open(W / "meta.json"))
    parts, ranks, _ = json.load(open(W / "vocab.json"))
    data = dict(
        decoder=model, planner=plan, meta=meta, parts=parts, ranks=ranks, step=step
    )
    for name in ["keys", "futures"]:
        data[name] = [array(np.fromfile(W / (name + ".raw"), "<u2"))]
    Path("weights.js").write_text(
        "globalThis.storyWeights=" + json.dumps(data, separators=(",", ":")) + ";\n"
    )


def read():
    return json.loads(Path("weights.js").read_text().split("=", 1)[1].strip()[:-1])


def restore(data, module):
    weights = {
        k: torch.from_numpy(unpack(v)).reshape(module.state_dict()[k].shape)
        for k, v in data.items()
    }
    module.load_state_dict(weights)
    return module


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--step", type=int, default=768)
    save(a.parse_args().step)
