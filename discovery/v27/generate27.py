"""Translate a workflow and write its code locally with the SenseLab Transformer."""

import argparse
import sys
import torch
from env27 import V26
from language import Translator
from writer26 import open_writer, assemble, spans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--explain", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    try:
        steps = Translator().parse(args.prompt)
        if args.explain:
            for i, (text, value) in enumerate(steps, 1):
                print(i, text.replace("@1@", value or ""), file=sys.stderr)
        model, codec = open_writer(V26 / "workflow")
        predictions = spans(model, codec, [s for s, _ in steps])
        print(assemble(steps, predictions), end="")
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
