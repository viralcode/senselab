"""Print a raw neural prediction for the chosen checkpoint without executing it."""

import argparse
from pathlib import Path

import torch

from examples24 import ROOT
from measure import predict
from train import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--weights", type=Path, default=ROOT / "adapted")
    parser.add_argument("--limit", type=int, default=128)
    options = parser.parse_args()
    torch.set_num_threads(2)
    model, codec = load(options.weights)
    if options.limit < 1:
        parser.error("The token limit must be positive")
    result = predict(model, codec, [options.prompt], limit=options.limit)[0]
    if not result:
        parser.error(
            "The model did not complete a draft. Shorten the prompt or adjust the token limit."
        )
    print(result, end="")


if __name__ == "__main__":
    main()
