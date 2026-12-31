"""Fetch the exact base checkpoint and SQuAD train/dev snapshots used by the reader."""

from pathlib import Path
from urllib.request import urlopen
import hashlib

DEST = Path(__file__).resolve().parent.parent / "work/v17"
HF = "https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/main/"
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
FILES = {
    "dev-v2.0.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    "train-v2.0.json": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "tiny/config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    "tiny/model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
    "tiny/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
if __name__ == "__main__":
    for name, sha in FILES.items():
        f = DEST / name
        f.parent.mkdir(exist_ok=True, parents=True)
        url = (HF if name.startswith("tiny/") else SQUAD) + f.name
        raw = f.read_bytes() if f.exists() else urlopen(url, timeout=180).read()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Snapshot mismatch: " + name)
        if not f.exists():
            f.write_bytes(raw)
        print(name, len(raw))
