"""Save or restore the trained modules before deployment quantization."""

import sys
import numpy as np
from prepare import W

keys = ["tuned768", "linked", "isolated"]
if sys.argv[1] == "save":
    np.savez_compressed(
        "trained.npz",
        **{
            label + "/" + k: v
            for label in keys
            for k, v in np.load(W / (label + ".npz")).items()
        },
    )
elif sys.argv[1] == "restore":
    with np.load("trained.npz") as a:
        for label in keys:
            np.savez(
                W / (label + ".npz"),
                **{
                    k.split("/", 1)[1]: a[k]
                    for k in a.files
                    if k.startswith(label + "/")
                },
            )
else:
    raise SystemExit("Specify save or restore")
