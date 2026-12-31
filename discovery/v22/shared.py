"""Load the original training corpus once, with its own data paths."""

import sys
from pathlib import Path

R = Path(__file__).resolve().parent
PREVIOUS = R.parent / "v21"

# The v21 scripts use local absolute imports. Keep those imports together so
# they resolve to the same modules whether launched from the ZIP or checkout.
sys.path.insert(0, str(PREVIOUS))
try:
    import algorithms
    import chains
    import data
    import everyday
    import practical
finally:
    sys.path.pop(0)

__all__ = [
    "PREVIOUS",
    "R",
    "algorithms",
    "chains",
    "data",
    "everyday",
    "fit",
    "practical",
]


def fit(*args, **kwargs):
    """Import PyTorch only for training and always write into this version."""
    sys.path.insert(0, str(PREVIOUS))
    try:
        from train import fit as train_writer
    finally:
        sys.path.pop(0)
    return train_writer(*args, output_dir=R, **kwargs)
