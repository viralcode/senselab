"""Fetch the frozen, external language weights and verify each file before use."""

from pathlib import Path
import hashlib, os, subprocess, tempfile, urllib.request, shutil

root = Path(__file__).resolve().parent
models = {
    "flan": "google/flan-t5-small",
    "mini": "sentence-transformers/all-MiniLM-L6-v2",
}
for line in (root / "models.sha256").read_text().splitlines():
    expected, item = line.split()
    target = root.parent / item

    def verified(path):
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected

    if target.exists() and verified(target):
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://huggingface.co/"
        + models[target.parent.name]
        + "/resolve/main/"
        + target.name
    )
    print("Downloading", url, flush=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        if shutil.which("curl"):
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "600",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
        else:
            with urllib.request.urlopen(url, timeout=600) as response, tmp.open(
                "wb"
            ) as out:
                shutil.copyfileobj(response, out)
        if not verified(tmp):
            raise ValueError("Checksum mismatch for " + item)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
print("All language files verified")
