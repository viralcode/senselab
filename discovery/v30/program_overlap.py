"""Build a display-only overlap index. Do not attach it to any model inputs."""
import base64
import hashlib
import re
from program_data import mixed, rows


def fingerprint_table(checkpoint):
    examples = mixed(rows("train", checkpoint["base"], 3120), checkpoint["variation"])
    fingerprint = hashlib.sha256(
        "".join(r["q"] + "\n" + r["code"] for r in examples).encode()
    ).hexdigest()
    if fingerprint != checkpoint["train_digest"]:
        raise ValueError(
            "Training corpus drift. Verify the Python version and generator."
        )
    outputs = {r["code"] for r in examples if r["code"]}

    def encode(texts):
        # A 96-bit prefix of a standard SHA-256 digest per distinct string.
        packed = sorted({hashlib.sha256(s.encode()).digest()[:12] for s in texts})
        assert len(packed) == len(texts)
        return base64.b64encode(b"".join(packed)).decode()

    return dict(
        count=len(outputs),
        exact=encode(outputs),
        masked=encode({re.sub(r"\d+", "#", s) for s in outputs}),
    )
