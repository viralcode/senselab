"""Save the full precision research parameters after a final training run."""

import torch
import numpy as np
from pathlib import Path
from safetensors.torch import save_file

root = Path(__file__).resolve().parent
work = root.parent / "work"


def save():
    t = work / "v17final"
    tensors = {
        "passages." + k: v
        for k, v in torch.load(
            t / "refined.pt", map_location="cpu", weights_only=True
        ).items()
    }
    tensors.update(
        {
            "multimodal." + k: v
            for k, v in torch.load(
                work / "v17/joint.pt", map_location="cpu", weights_only=True
            ).items()
        }
    )
    tensors["passages.idf"] = torch.from_numpy(np.load(t / "refined.npz")["idf"])
    save_file(
        tensors,
        work / "full17.safetensors",
        metadata={"vocabulary": (t / "vocab.json").read_text()},
    )


if __name__ == "__main__":
    save()
