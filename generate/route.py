"""Build leave-one-window-out training routes and held-out routes."""

import subprocess
from ctypes import CDLL, c_bool, c_int
from ctypes import c_void_p as ptr
from pathlib import Path

import numpy as np


def routes():
    subprocess.run(
        ["c++", "-O3", "-std=c++17", "-fPIC", "-shared", "neighbors.cpp", "-o", "neighbors.so"],
        check=True,
    )
    fn = CDLL("./neighbors.so").match
    fn.argtypes = [c_int, ptr, ptr, ptr, c_int, c_bool, ptr, ptr]
    fn.restype = None
    cache = Path("cache")
    cache.mkdir(exist_ok=True)
    d = np.load("tokens.npz")
    train = d["train"].ravel()
    order = np.flatnonzero(
        (np.arange(len(train)) % 64 < 63) & (train != 0) & (np.roll(train, -1) != 0)
    ).astype("i")
    for j in reversed(range(5)):
        keys = np.where(order % 64 < j, 0, train[order - j])
        order = order[np.argsort(keys, kind="stable")]
    for split in ["train", "test"]:
        x = d[split]
        shape = (len(x) * 63, 8)
        ids = np.full(shape, -1, "i")
        f = np.zeros((*shape, 7), "uint8")
        fn(
            len(x),
            x.ctypes.data,
            train.ctypes.data,
            order.ctypes.data,
            len(order),
            split == "train",
            ids.ctypes.data,
            f.ctypes.data,
        )
        active = ids[:, 0] >= 0
        print(
            split,
            active.sum(),
            "of",
            len(ids),
            "covered passage nets",
            np.unique(ids[ids >= 0] // 64).size,
            flush=True,
        )
        if split == "train":
            assert not np.any(ids // 64 == np.arange(len(x)).repeat(63)[:, None])
        np.save(cache / (split + "-pos.npy"), ids)
        np.save(cache / (split + "-features.npy"), f)


if __name__ == "__main__":
    routes()
