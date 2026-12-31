"""Replay the released model without fitting it again. Run scripts from discovery/."""

import sys

sys.path.insert(0, ".")
from mention import Finder, inputs
from train import torch, W, Path, json, base64, np, Memory


def unpack(name, model):
    data = json.loads(Path(name + ".js").read_text().split("=", 1)[1].strip()[:-1])
    model.load_state_dict(
        {
            k: torch.from_numpy(
                np.frombuffer(base64.b64decode(b), "<f4").copy().reshape(sh)
            )
            for k, (sh, b) in data.items()
            if k != "idf"
        }
    )
    return model.eval()


if __name__ == "__main__":
    with torch.no_grad():
        m = unpack("finder", Finder())
        torch.cat([m(v) for v in inputs("blind").split(256)]).numpy().tofile(
            W / "predicted.logits"
        )
