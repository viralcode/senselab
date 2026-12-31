"""Assemble the offline code writer after installing the pinned JS dependency."""

import base64, gzip, html, zipfile, sys
from pathlib import Path

R = Path(__file__).resolve().parent
pkg = Path(sys.argv[2] if len(sys.argv) > 2 else R) / "node_modules/@wllama/wllama"
out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)


def b64(b):
    return base64.b64encode(b).decode()


esm = (pkg / "esm/index.min.js").read_text()
# Classic workers allow local file tabs in Chromium. The single-thread worker
# contains no imports. A data URL avoids cross-origin requests from file tabs.
worker = 'new Worker(r,{type:"module"})'
assert esm.count(worker) == 1
esm = esm.replace(worker, "new Worker(r)")


def read(f):
    return (R / f).read_text()


app = read("index.html").replace("__APP__", read("writer.js") + "\n" + read("app.js"))
app = app.replace(
    "__MODEL__", b64(gzip.compress((R / "writer.json").read_bytes(), mtime=0))
)
app = app.replace("__WASM__", b64((pkg / "esm/single-thread/wllama.wasm").read_bytes()))
app = app.replace("__RUNTIME__", esm).replace(
    "__MIT__",
    html.escape((pkg / "LICENCE").read_text() + "\n\n" + read("llama-LICENSE.txt")),
)
out.joinpath("SenseLab20.html").write_text(app)
with zipfile.ZipFile(out / "SenseLab20.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("SenseLab20/SenseLab20.html", app)
    for f in sorted(R.iterdir()):
        if (
            f.is_file()
            and f.suffix in {".py", ".md", ".js", ".json", ".html", ".txt"}
            and "SenseLab20" not in f.name
        ):
            z.write(f, "SenseLab20/discovery/v20/" + f.name)
