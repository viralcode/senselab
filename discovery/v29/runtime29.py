"""Use the same int8 model and JS decoder in all three runtimes."""

import base64, json, sys, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def load(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        meta["arrays"] = {
            k: base64.b64encode(v.tobytes()).decode() for k, v in data.items()
        }
    return meta


def infer(path, prompts, width=1):
    req = dict(model=load(path), prompts=prompts, width=width)
    return json.loads(
        subprocess.check_output(
            ["node", str(ROOT / "generate.cjs")], input=json.dumps(req), text=True
        )
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--beam", type=int, default=1, choices=range(1, 9))
    p.add_argument("--weights", type=Path, default=ROOT / "writer29")
    a = p.parse_args()
    predictions = infer(a.weights, [a.prompt], a.beam)[0]
    if not predictions:
        raise SystemExit("No complete draft")
    print(predictions[0]["code"])
