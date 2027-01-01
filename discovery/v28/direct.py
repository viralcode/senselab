"""Unconstrained decoding from the full input. No step parser, lookup or fallback."""

from pathlib import Path
import argparse, torch
import repositories
from inference import open_writer, increment

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def generate(net, codec, prompt, prefix=""):
    seq = [1] + codec.encode(prompt.strip()) + [2] + codec.encode(prefix)
    if len(seq) > 160:
        raise ValueError("Shorten the request and prefix to 160 tokens combined.")
    cache = [None] * len(net.blocks)
    ids = torch.tensor([seq])
    raw = []
    for _ in range(256 - len(seq)):
        z = increment(net, ids, cache)
        ids = z.argmax(-1, keepdim=True)
        token = ids.item()
        if token < 8:
            try:
                return prefix + codec.decode(raw), token == 3
            except UnicodeError:
                return prefix, False
        raw.append(token)
    try:
        return prefix + codec.decode(raw), False
    except UnicodeError:
        return prefix, False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--prefix", default="")
    p.add_argument("--model", type=Path, default=ROOT / "direct")
    args = p.parse_args()
    torch.set_num_threads(1)
    code, ok = generate(*open_writer(args.model), args.prompt, args.prefix)
    print(code)
    if not ok:
        raise SystemExit("Incomplete prediction")
