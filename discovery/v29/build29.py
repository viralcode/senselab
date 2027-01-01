"""Offline browser package, with the older modes kept intact."""

from pathlib import Path
import argparse, sys, tempfile, subprocess, zipfile, json
from runtime29 import ROOT, load
from runner29 import markup
from html import escape


def once(s, needle, replacement):
    if s.count(needle) != 1:
        raise ValueError(needle)
    return s.replace(needle, replacement)


def render(base):
    s = (
        base.read_text()
        .replace("SenseLab 28", "SenseLab 29")
        .replace("discovery/v28", "discovery/v29")
    )
    s = once(s, 'class="version">28<', 'class="version">29<')
    s = once(
        s,
        '<button aria-pressed="true" data-view="classic28">',
        '<button aria-pressed="true" data-view="studio29">Python studio</button><button aria-pressed="false" data-view="classic28">',
    )
    s = once(
        s,
        '<div id="classic28">',
        (ROOT / "studio.html").read_text() + '<div id="classic28" hidden>',
    )
    data = json.dumps(load(ROOT / "writer29"), separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    js = "\n".join(
        (ROOT / f).read_text() for f in ("writer.js", "revisions.js", "studio.js")
    )
    if "</script" in js.lower():
        raise ValueError("Unexpected script end")
    s = once(
        s,
        '<pre class="license" id="credits">',
        '<pre class="license" id="credits">'
        + escape((ROOT / "PYTHON-NOTICES.txt").read_text())
        + "\n",
    )
    return once(
        s,
        "</body>",
        markup()
        + '<script type="application/json" id="model29">'
        + data
        + "</script><script>\n(()=>{\n"
        + js
        + "\n})();</script></body>",
    )


def compact(page):
    # Keep the new model and interpreter only. All inference code is identical.
    shell = page[: page.index("<main>")].replace("Loading weights", "Local writer")
    footer = page[page.index("<footer>") : page.index("</footer>") + 9]
    runtime = page[page.index('<script type="application/json" id="py-assets-29">') :]
    notices = escape((ROOT / "PYTHON-NOTICES.txt").read_text())
    return (
        shell
        + "<main>"
        + (ROOT / "studio.html").read_text()
        + '<details class="card"><summary>Python runtime licenses</summary><pre class="license">'
        + notices
        + "</pre></details></main>"
        + footer
        + runtime
    )


def build(out, base, html_only):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as dest:
        if base is None:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT.parent / "v28" / "build28.py"),
                    dest,
                    "--html-only",
                ],
                check=True,
            )
            base = Path(dest) / "SenseLab28.html"
        html = out / "SenseLab29.html"
        page = render(base)
        html.write_text(page)
        slim = out / "SenseLab29-Studio.html"
        slim.write_text(compact(page))
    if html_only:
        return
    with zipfile.ZipFile(
        out / "SenseLab29.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        z.write(html, "SenseLab29/" + html.name)
        z.write(slim, "SenseLab29/" + slim.name)
        for n in range(21, 30):
            folder = ROOT.parent / f"v{n}"
            for f in sorted(folder.iterdir()):
                if (
                    f.is_file()
                    and f.suffix
                    in {".txt", ".json", ".md", ".npz", ".py", ".js", ".cjs", ".html"}
                    and not f.name.startswith("SenseLab")
                ):
                    z.write(f, "SenseLab29/discovery/" + folder.name + "/" + f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--html-only", action="store_true")
    build(**vars(p.parse_args()))
