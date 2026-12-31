"""Assemble the offline app using only the Python standard library."""

from pathlib import Path
import sys, zipfile, json, base64

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parents[1] / "readings"


def html():
    text = (ROOT / "index.html").read_text(encoding="utf8")
    for key, file in [
        ("WEIGHTS", ROOT / "weights.gz"),
        ("CORPUS", CORPUS / "passages.json.gz"),
    ]:
        text = text.replace(
            "__" + key + "__", base64.b64encode(file.read_bytes()).decode()
        )
    sources = json.loads((CORPUS / "sources.json").read_text(encoding="utf8"))
    return text.replace(
        "__SOURCES__", json.dumps(sources).replace("<", "\\u003c")
    ).replace(
        "/*LAB*/",
        (ROOT / "evidence.js").read_text(encoding="utf8")
        + "\n"
        + (ROOT / "lab.js").read_text(encoding="utf8"),
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.write_text(html(), encoding="utf8")
    if len(sys.argv) > 2:
        with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) as z:
            z.write(dest, "SenseLab16.1/SenseLab16.1.html")
            for p in sorted(ROOT.iterdir()):
                if p.is_file():
                    z.write(p, "SenseLab16.1/discovery/v16/" + p.name)
            for name in [
                "language.py",
                "adapter.py",
                "requirements.txt",
                "models.sha256",
                "fetch.py",
            ]:
                z.write(
                    ROOT.parent / "v13" / name, "SenseLab16.1/discovery/v13/" + name
                )
            for name in ["sources.json", "passages.json.gz"]:
                z.write(CORPUS / name, "SenseLab16.1/readings/" + name)
            z.write(ROOT / "START.txt", "SenseLab16.1/START.txt")
            full = ROOT.parent / "work/full16.safetensors"
            if full.is_file():
                z.write(full, "SenseLab16.1/discovery/work/full16.safetensors")
