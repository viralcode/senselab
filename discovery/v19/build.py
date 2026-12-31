"""Build the portable file. Only standard library modules are required."""

from pathlib import Path
import base64, json, gzip, html, sys, zipfile

ROOT = Path(__file__).resolve().parent


def build(with_room=False):
    template = (ROOT / "index.html").read_text()
    params = {
        k: json.loads(
            (
                (ROOT if k in ["routes", "guide"] else ROOT.parent / "v18")
                / (k + ".json")
            ).read_bytes()
        )
        for k in ("decoder", "digits", "routes", "guide")
    }
    blob = base64.b64encode(
        gzip.compress(
            json.dumps(params, separators=(",", ":")).encode(), mtime=0, compresslevel=6
        )
    ).decode()
    js = "\n".join(
        (ROOT / f).read_text()
        for f in ["engine.js", "grammar.js", "discover.js", "panel.js", "ui.js"]
    )
    assert "</script" not in js.lower()
    page = template.replace("__WEIGHTS__", blob).replace("/*JS*/", js)
    for key, name in [("CC", "CC-BY-4.0.txt"), ("MIT", "Keon-MIT.txt")]:
        page = page.replace(
            "__" + key + "__", html.escape((ROOT.parent / "v18" / name).read_text())
        )
    if with_room:
        page = page.replace(
            "<!--ROOM-->", '<a href="SenseLab17.html">Reading room ↗</a>'
        )
    return page


if __name__ == "__main__":
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "SenseLab19.html")
    output.write_text(build(), encoding="utf8")
    if len(sys.argv) > 2:
        with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) as z:
            room = Path(sys.argv[3]) if len(sys.argv) > 3 else None
            z.writestr("SenseLab19/SenseLab19.html", build(bool(room)))
            if room:
                z.write(room, "SenseLab19/SenseLab17.html")
            for f in sorted(ROOT.iterdir()):
                if f.is_file():
                    z.write(f, "SenseLab19/discovery/v19/" + f.name)
            z.write(ROOT / "START.txt", "SenseLab19/START.txt")
            for f in sorted((ROOT.parent / "v18").iterdir()):
                if f.is_file():
                    z.write(f, "SenseLab19/discovery/v18/" + f.name)
