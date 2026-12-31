"""Assemble the offline app using only the Python standard library."""

from pathlib import Path
import sys, zipfile, json, base64, corpus

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parents[1] / "readings"


def html():
    text = (ROOT / "index.html").read_text(encoding="utf8")
    for key, file in [
        ("WEIGHTS", ROOT / "weights.gz"),
        ("CORPUS", None),
        ("QA", ROOT / "qa.gz"),
        ("DOMAIN", ROOT / "domain.gz"),
    ]:
        text = text.replace(
            "__" + key + "__",
            base64.b64encode(
                file.read_bytes() if file else corpus.pack(corpus.rows())
            ).decode(),
        )
    sources = corpus.sources()
    import html as escape_html

    text = text.replace(
        "<!--LICENSE-->",
        '<details><summary>Reader license</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + escape_html.escape((ROOT / "QA-LICENSE.txt").read_text())
        + "</pre></details>",
    )
    return text.replace(
        "__SOURCES__", json.dumps(sources).replace("<", "\\u003c")
    ).replace(
        "/*LAB*/",
        (ROOT / "qa.js").read_text(encoding="utf8")
        + "\n"
        + (ROOT / "evidence.js").read_text(encoding="utf8")
        + "\n"
        + (ROOT / "lab.js").read_text(encoding="utf8"),
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.write_text(html(), encoding="utf8")
    if len(sys.argv) > 2:
        with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) as z:
            z.write(dest, "SenseLab17/SenseLab17.html")
            for p in sorted(ROOT.iterdir()):
                if p.is_file():
                    z.write(p, "SenseLab17/discovery/v17/" + p.name)
            for name in [
                "language.py",
                "adapter.py",
                "requirements.txt",
                "models.sha256",
                "fetch.py",
            ]:
                z.write(ROOT.parent / "v13" / name, "SenseLab17/discovery/v13/" + name)
            for name in ["sources.json", "passages.json.gz"]:
                z.write(CORPUS / name, "SenseLab17/readings/" + name)
            z.write(ROOT / "START.txt", "SenseLab17/START.txt")
            for name in ["weights.gz", "continuation.json"]:
                prev = ROOT.parent / "v16" / name
                if prev.exists():
                    z.write(prev, "SenseLab17/discovery/v16/" + name)
            full = ROOT.parent / "work/full17.safetensors"
            if full.is_file():
                z.write(full, "SenseLab17/discovery/work/full17.safetensors")
            qa = ROOT.parent / "work/v17/qa-2.safetensors"
            if qa.exists():
                z.write(qa, "SenseLab17/discovery/work/v17/qa-2.safetensors")

            for f in ["domain.safetensors", "qa-1.safetensors"]:
                path = ROOT.parent / "work/v17" / f
                if path.exists():
                    z.write(path, "SenseLab17/discovery/work/v17/" + f)
