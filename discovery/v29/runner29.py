"""Embed pinned Pyodide assets for offline, short-lived browser workers."""

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
VERSION = "314.0.8"
NAME = f"pyodide-{VERSION}.tgz"
SHA256 = "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb"
ASSETS = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
)


def markup(source_dir=ROOT):
    path = ROOT.parent / "work" / "v29" / NAME
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urlopen(f"https://registry.npmjs.org/pyodide/-/{NAME}", timeout=90) as r:
            raw = r.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected Pyodide archive. Check the pinned package version."
        )
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        assets = {
            name: base64.b64encode(tar.extractfile("package/" + name).read()).decode()
            for name in ASSETS
        }
    # file:// in Chromium rejects module workers. Bundle the two pinned modules
    # into a single classic blob and disable importScripts entirely.
    loader = base64.b64decode(assets.pop("pyodide.mjs")).decode()
    glue = base64.b64decode(assets.pop("pyodide.asm.mjs")).decode()
    if (
        loader.count("export{dt as loadPyodide,U as version};") != 1
        or glue.count("export default _createPyodideModule;") != 1
    ):
        raise ValueError("Unexpected Pyodide ESM entry points")
    loader = loader.split("export{dt as loadPyodide,U as version};")[0]
    glue = glue.replace("export default _createPyodideModule;", "").replace(
        "import.meta.url", "self.location.href"
    )
    bundle = (
        '"use strict";self.importScripts=undefined;\nconst loadPyodide=(()=>{'
        + loader
        + "return dt;})();\n"
        + glue
        + "\nconst createPyodideModule=_createPyodideModule;\n"
    )
    assets["runtime.js"] = base64.b64encode(bundle.encode()).decode()
    js = (source_dir / "runner29.js").read_text()
    worker = (source_dir / "py-worker.js").read_text()
    if "</script" in (js + worker).lower():
        raise ValueError("Unexpected closing script tag")
    return (
        '<script type="application/json" id="py-assets-29">'
        + json.dumps(assets, separators=(",", ":"))
        + '</script><script type="text/plain" id="py-worker-29">'
        + worker
        + "</script><script>"
        + js
        + "</script>"
    )
