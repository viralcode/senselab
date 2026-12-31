"""Append the new weights to the existing inference-only model."""

import json
import struct

import numpy as np

from corpus import ROOT

# isort: split
import export


def pack():
    base = export.pack()
    size = 4 + struct.unpack_from("<I", base)[0]
    meta = json.loads(base[4:size])
    data = bytearray(base[size:])
    for name in ["skills", "reduce", "review"]:
        item = json.loads((ROOT / f"{name}.json").read_text())
        item["stats"].pop("epochs", None)
        scales = item.pop("scales", {})
        item["ranges"] = {}
        with np.load(ROOT / f"{name}.npz", allow_pickle=False) as arrays:
            for key, arr in arrays.items():
                item["ranges"][key] = [len(data) // 4, *arr.shape]
                data += (arr.astype("<f4") * scales.get(key, 1)).astype("<f4").tobytes()
        meta[name] = item
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return struct.pack("<I", len(header)) + header + data


if __name__ == "__main__":
    import sys
    from pathlib import Path

    Path(sys.argv[1]).write_bytes(pack())
