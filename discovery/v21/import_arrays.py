"""Convert a SenseLab 20 array writer checkpoint to the v21 storage format."""

import json, sys
from pathlib import Path
import numpy as np


def convert(filename, dest):
    model = json.loads(Path(filename).read_text())
    weights = {k: np.array(v, dtype="float32") for k, v in model.pop("params").items()}
    assert sum(w.size for w in weights.values()) == 267766
    np.savez_compressed(dest / "arrays.npz", **weights)
    model["stats"] = dict(max_len=93, parameters=267766, programs=249, pairs=15936)
    (dest / "arrays.json").write_text(json.dumps(model, separators=(",", ":")))


if __name__ == "__main__":
    convert(sys.argv[1], Path(__file__).resolve().parent)
