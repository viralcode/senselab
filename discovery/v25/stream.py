"""Checked, deterministic data access. Use -100 for masked labels and for tail padding."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from corpus import Codec, digest


class Stream:
    def __init__(self, folder, seq, seed, check=True):
        folder = Path(folder)
        self.fingerprint = digest(folder / "manifest.json")
        self.manifest = json.loads((folder / "manifest.json").read_text())
        if digest(folder / "vocab.json") != self.manifest["vocab_sha256"]:
            raise ValueError("Corrupt vocabulary")
        self.codec = Codec(json.loads((folder / "vocab.json").read_text()))
        self.blocks = []
        self.seed = seed
        self.seq = seq
        self.ends = []
        count = 0
        for entry in self.manifest["blocks"]:
            name = entry["stem"]
            if Path(name).name != name:
                raise ValueError("Invalid block path")
            paths = [folder / (name + ext) for ext in (".ids", ".idx")]
            if check:
                for path in paths:
                    if digest(path) != entry["sha256"][path.name]:
                        raise ValueError("Damaged shard " + name)
            ids = np.memmap(paths[0], dtype="<u2", mode="r")
            idx = np.memmap(paths[1], dtype="<u4", mode="r").reshape(-1, 2)
            if (
                len(ids) != entry["tokens"]
                or len(idx) != entry["rows"]
                or not len(idx)
                or idx[0, 0] != 0
            ):
                raise ValueError("Invalid shard offsets")
            if check:
                if (
                    ids.max() >= len(self.codec.words)
                    or (idx[1:, 0] <= idx[:-1, 0]).any()
                ):
                    raise ValueError("Invalid shard")
                end = np.r_[idx[1:, 0], len(ids)]
                if (
                    np.any(idx[:, 0].astype(np.int64) + idx[:, 1] + 1 >= end)
                    or (ids[end - 1] != 3).any()
                ):
                    raise ValueError("Invalid target boundary")
            self.blocks.append((ids, idx))
            count += math.ceil((len(ids) - 1) / seq)
            self.ends.append(count)
        self.size = count
        self.epoch = -1

    def window(self, k):
        # Each input window predicts the following token. Only Python targets
        # and their end markers incur loss. EOS separates packed examples.
        b = int(np.searchsorted(self.ends, k, side="right"))
        a = (k - (self.ends[b - 1] if b else 0)) * self.seq
        ids, idx = self.blocks[b]
        z = min(a + self.seq + 1, len(ids))
        x = np.zeros(self.seq + 1, dtype=np.int64)
        x[: z - a] = ids[a:z]
        row = idx[:, 0].searchsorted(a, side="right") - 1
        rows = idx[row : idx[:, 0].searchsorted(z)]
        positions = np.arange(a + 1, z)
        ranges = rows[rows[:, 0].searchsorted(positions, side="right") - 1]
        y = np.full(self.seq, -100, dtype=np.int64)
        y[: len(positions)] = np.where(
            positions > ranges[:, 0] + ranges[:, 1], x[1 : len(positions) + 1], -100
        )
        return x[:-1], y

    def batch(self, cursor, size, device):
        pairs = []
        for i in range(cursor, cursor + size):
            epoch, pos = divmod(i, self.size)
            if epoch != self.epoch:
                self.order = np.random.default_rng(self.seed + epoch).permutation(
                    self.size
                )
                self.epoch = epoch
            pairs.append(self.window(int(self.order[pos])))
        answer = []
        for side in zip(*pairs):
            a = torch.from_numpy(np.stack(side))
            if device.type == "cuda":
                a = a.pin_memory()
            answer.append(a.to(device, non_blocking=True))
        return answer
