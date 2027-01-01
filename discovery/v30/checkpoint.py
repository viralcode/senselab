"""Read the original quantized decoder for fitting extensions."""
import torch, base64
from build import load

meta = load(include_instruction=False)


def frozen(name, cols=None):
    raw = bytearray(base64.b64decode(meta["arrays"][name]))
    if name in meta["scales"]:
        a = torch.frombuffer(raw, dtype=torch.int8).float() * meta["scales"][name]
    else:
        a = torch.frombuffer(raw, dtype=torch.float32)
    return a if not cols else a.reshape(-1, cols)
