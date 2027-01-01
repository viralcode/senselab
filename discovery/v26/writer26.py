"""Generate each Python span autoregressively. No task catalog or reference code."""

import argparse
import ast
from collections import defaultdict
from pathlib import Path

import torch

from paths26 import ROOT

# isort: split
from inference import increment, open_writer

from prompts import normalize, restore, split


@torch.inference_mode()
def spans(model, codec, parts):
    device = model.token.weight.device
    groups = defaultdict(list)
    for part in parts:
        ids = [1] + codec.encode(part) + [2]
        groups[len(ids)].append((part, ids))
    predictions = {}
    for group in groups.values():
        ids = torch.tensor([ids for _, ids in group], device=device)
        cache = [None] * len(model.blocks)
        paths = [[] for _ in group]
        worst = [1.0] * len(group)
        done = set()
        for _ in range(64):
            values, tokens = increment(model, ids, cache).softmax(-1).max(-1)
            ids = tokens.unsqueeze(-1)
            for i, (token, prob) in enumerate(
                zip(tokens.tolist(), values.tolist(), strict=True)
            ):
                if i in done:
                    continue
                if token == 3:
                    done.add(i)
                else:
                    paths[i].append(token)
                    worst[i] = min(worst[i], prob)
            if len(done) == len(group):
                break
        for i, (part, _) in enumerate(group):
            try:
                predictions[part] = (
                    (codec.decode(paths[i]), worst[i]) if i in done else ("", 0.0)
                )
            except UnicodeError:
                predictions[part] = ("", 0.0)
    return predictions


def assemble(steps, predictions):
    chunks = []
    for idx, (text, literal) in enumerate(steps):
        raw, score = predictions[text]
        if not raw or score < 0.40:
            raise ValueError(f"Uncertain about step {idx + 1}")
        chunks.append(restore(raw, literal))
    code = "".join(chunks)
    # Reject invalid layouts. Never insert syntax, edit, or rerank a draft.
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError("Invalid Python draft") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Begin with an input step and finish with a result.")
    body = tree.body[0].body
    if (
        len(body) != len(steps)
        or not isinstance(body[-1], ast.Return)
        or not all(isinstance(node, ast.Assign) for node in body[:-1])
    ):
        raise ValueError(
            "Expected one input, intermediate assignments and a final return."
        )
    if any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.FloorDiv, ast.Mod))
        and isinstance(n.right, ast.Constant)
        and n.right.value == 0
        for n in ast.walk(tree)
    ):
        raise ValueError("Zero divisor")
    return code


def write(model, codec, prompt):
    steps = [normalize(part) for part in split(prompt)]
    return assemble(steps, spans(model, codec, [q for q, _ in steps]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--weights", type=Path, default=ROOT / "workflow")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    torch.set_num_threads(3)
    net, vocab = open_writer(a.weights)
    try:
        print(write(net.to(a.device), vocab, a.prompt), end="")
    except ValueError as e:
        p.error(str(e))
