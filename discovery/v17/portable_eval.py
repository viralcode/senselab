"""Evaluate both released, quantized sensor models on exactly the same feature arrays."""

from pathlib import Path
import gzip, base64, json
import numpy as np

ROOT = Path(__file__).resolve().parent


def unit(z):
    return z / np.maximum(1e-9, np.linalg.norm(z, axis=1, keepdims=True))


def infer(path, data):
    w = json.load(gzip.open(path))
    layers = {
        k: np.frombuffer(base64.b64decode(v["data"]), np.int8)
        .astype("float32")
        .reshape(v["shape"])
        * v["scale"]
        for k, v in w["layers"].items()
    }

    def tower(name, x):
        for i in [0, 3]:
            p = f"{name}.{i}"
            x = x @ layers[p + ".weight"].T + layers[p + ".bias"]
            if i == 0:
                x = np.maximum(x, 0)
        return unit(x)

    image = tower("image", data["image"])
    audio = tower("sound", data["sound"])
    anchors = unit(layers["text"])
    pred = {
        k: (z @ anchors.T).argmax(1)
        for k, z in [
            ("image", image),
            ("audio", audio),
            ("aligned", unit(image + audio)),
        ]
    }
    return w["topics"], {k: v == data["y"] for k, v in pred.items()}


if __name__ == "__main__":
    import sys

    data = np.load(ROOT.parent / "work/v17/test.npz")
    old_path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "v16/weights.gz"
    )
    names, a = infer(old_path, data)
    new, b = infer(ROOT / "weights.gz", data)
    assert new == names
    result = {"n": len(data["y"])}
    for key in a:
        result[key] = dict(
            v16_correct=int(a[key].sum()),
            v17_correct=int(b[key].sum()),
            gained=int((~a[key] & b[key]).sum()),
            lost=int((a[key] & ~b[key]).sum()),
        )
    print(result)
    (ROOT / "portable_eval.json").write_text(json.dumps(result, indent=2) + "\n")
