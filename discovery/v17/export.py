"""Quantize the trained networks. Export the portable browser runtime parameters."""

import json, gzip, base64, shutil
import torch
import numpy as np
from joint import Aligned, quantized, TEXT, OUT, WORDS
from text import ROOT, CORPUS


def b64(raw):
    return base64.b64encode(raw).decode()


if __name__ == "__main__":
    data = np.load(TEXT / "refined.npz")
    vocab = json.loads((TEXT / "vocab.json").read_text())
    model = Aligned(torch.zeros(len(WORDS), 64))
    model.load_state_dict(torch.load(OUT / "joint.pt", weights_only=True))
    layers = quantized(model)
    for l in layers.values():
        l["data"] = b64(l["data"])
    pack = dict(**vocab, topics=WORDS, layers=layers, idf=data["idf"].round(4).tolist())
    for k in ["words", "memory"]:
        pack[k] = b64(
            np.clip(np.round(data[k] * 191), -127, 127).astype("int8").tobytes()
        )
    pack["examples"] = {
        k: {ext: b64((OUT / (k + "." + ext)).read_bytes()) for ext in ["png", "wav"]}
        for k in ["mercy", "wisdom", "love", "anger", "peace"]
    }
    payload = gzip.compress(
        json.dumps(pack, separators=(",", ":")).encode(), compresslevel=4, mtime=0
    )
    (ROOT / "weights.gz").write_bytes(payload)
    for path in [TEXT / "continuation.json", OUT / "sensors.json", OUT / "fonts.json"]:
        shutil.copy(path, ROOT / path.name)
    print("Exported", len(payload))
