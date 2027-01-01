"""Build an offline page and reproducible source archive."""

import html as markup
import argparse, base64, json, subprocess, sys, tempfile, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V27 = ROOT.parent / "v27"
V26 = ROOT.parent / "v26"


def payload(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        meta["arrays"] = {
            k: base64.b64encode(v.tobytes()).decode() for k, v in data.items()
        }
    return json.dumps(meta, separators=(",", ":")).replace("<", "\\u003c")


def once(s, needle, replacement):
    if s.count(needle) != 1:
        raise ValueError(needle)
    return s.replace(needle, replacement)


def render(base, writer):
    page = base.read_text()
    page = (
        once(page, 'class="version">27<', 'class="version">28<')
        .replace("SenseLab 27", "SenseLab 28")
        .replace("discovery/v27", "discovery/v28")
    )
    page = once(
        page,
        '<pre class="license" id="credits">',
        '<pre class="license" id="credits">'
        + markup.escape((ROOT / "NOTICES.txt").read_text())
        + "\n",
    )
    page = once(page, "<main>", "<main>" + (ROOT / "panel.html").read_text())
    page = once(page, '<div id="classic28"></div>', '<div id="classic28">')
    page = once(page, "</main>", "</div></main>")
    # Make the same restricted worker available to the new list tab.
    page = once(
        page,
        "async function runLocal(source, args) {",
        "window.runLocal=runLocal;\nasync function runLocal(source, args) {",
    )
    transformer = once(
        (V26 / "transformer.js").read_text(),
        "return { write, encode };",
        (ROOT / "complete.js").read_text(),
    )
    script = "\n".join(
        [
            transformer,
            *[
                (ROOT / p).read_text()
                for p in ("search.js", "adapt.js", "challenge.js", "exact.js", "ui.js")
            ],
        ]
    )
    if "</script" in script.lower():
        raise ValueError("script terminator")
    data = (
        '<script type="application/json" id="weights28">'
        + (ROOT / "anchor.json").read_text()
        + '</script><script type="application/json" id="writer28">'
        + payload(writer)
        + '</script><script type="application/json" id="mixed28">'
        + payload(ROOT / "mixed")
        + "</script>"
    )
    return once(
        page,
        "</body>",
        data + "<script>\n(()=>{\n" + script + "\n})();</script></body>",
    )


def build(out, base=None, writer=ROOT / "direct", html_only=False):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as dest:
        if base is None:
            subprocess.run(
                [sys.executable, str(V27 / "build27.py"), dest, "--html-only"],
                check=True,
            )
            base = Path(dest) / "SenseLab27.html"
        html = out / "SenseLab28.html"
        html.write_text(render(base, writer))
    if html_only:
        return
    if writer != ROOT / "direct":
        raise ValueError("Use --html-only with experimental weights")
    with zipfile.ZipFile(
        out / "SenseLab28.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        z.write(html, "SenseLab28/" + html.name)
        for n in range(21, 29):
            folder = ROOT.parent / f"v{n}"
            for f in sorted(folder.iterdir()):
                if (
                    f.is_file()
                    and f.suffix
                    in {".txt", ".json", ".md", ".npz", ".py", ".js", ".cjs", ".html"}
                    and not f.name.startswith("SenseLab")
                ):
                    z.write(f, "SenseLab28/discovery/" + folder.name + "/" + f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--writer", type=Path, default=ROOT / "direct")
    p.add_argument("--html-only", action="store_true")
    build(**vars(p.parse_args()))
