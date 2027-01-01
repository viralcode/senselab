"""Export an in-progress training checkpoint for development experiments."""

import sys, json, torch
from pathlib import Path
import repositories
from network import Network
from train import export
from stream import Stream


def snapshot(data, run, out):
    ck = torch.load(run / "resume.pt", weights_only=True, map_location="cpu")
    s = Stream(data, 256, 2501)
    assert s.fingerprint == ck["plan"]["fingerprint"]
    cfg = {**ck["plan"]["config"], "branches": ck["branches"]}
    model = Network(**cfg)
    model.load_state_dict(ck["weights"])
    export(model, s.codec, ck["state"]["history"], out)
    print(ck["state"]["step"])


if __name__ == "__main__":
    snapshot(*map(Path, sys.argv[1:]))
