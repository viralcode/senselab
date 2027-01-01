import base64
import gzip
import html
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent / "v24"
PREVIOUS = R.parent / "v21"
V22 = R.parent / "v22"
V23 = R.parent / "v23"
V25 = R.parent / "v25"


def payload(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    del meta["history"]
    arrays = {}
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        for key, value in data.items():
            arrays[key] = base64.b64encode(value.tobytes()).decode()
    return json.dumps(dict(**meta, arrays=arrays), separators=(",", ":"))


def assemble(dest, modules, *, html_only=False):
    out = Path(dest).resolve()
    out.mkdir(exist_ok=True, parents=True)
    modules = Path(modules).resolve() / "node_modules"

    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "syntax.js"
        legacy = Path(tmp) / "legacy.bin"
        subprocess.run(
            [sys.executable, str(V23 / "bundle.py"), str(legacy)], check=True
        )
        binary = legacy.read_bytes()

        subprocess.run(
            [
                str(modules / ".bin/esbuild"),
                str(V22 / "parser.js"),
                "--bundle",
                "--minify",
                "--outfile=" + str(file),
            ],
            check=True,
            env=dict(os.environ, NODE_PATH=str(modules)),
        )
        parser = file.read_text()
    credits = "Training includes adapted MBPP by Google Research, Austin et al. (2021), https://github.com/google-research/google-research/tree/master/mbpp under CC BY 4.0. Normalized Python and prompt variations. Adapted from 30 seconds of code (https://github.com/30-seconds/30-seconds-of-python, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/), Keon (https://github.com/keon/algorithms) and TheAlgorithms contributors (https://github.com/TheAlgorithms/Python). Adaptations include excerpting, formatting and behavior changes.\n"
    for name in ["Keon-MIT.txt", "TheAlgorithms-MIT.txt", "CC-BY-4.0.txt"]:
        credits += "\n" + (PREVIOUS / name).read_text()
    credits += "\nMicroPython\n" + (V22 / "MicroPython-MIT.txt").read_text()
    credits += "\nBrowser parser\n"
    for name in ["common", "highlight", "lr", "python"]:
        credits += (
            "\n@lezer/"
            + name
            + "\n"
            + (modules / "@lezer" / name / "LICENSE").read_text()
        )
    micro = modules / "@micropython/micropython-webassembly-pyscript"
    # A classic worker works under file://, where a blob module may fail CORS.
    worker = (
        (micro / "micropython.mjs")
        .read_text()
        .replace("export default _createMicroPythonModule;", "")
        .replace("export async function", "async function")
        .replace("import.meta.url", "self.location.href")
        .encode()
        + b"\n"
        + (V23 / "worker.js").read_bytes()
    )
    js = (
        parser
        + "\n"
        + (V23 / "decoder.js").read_text()
        + "\n"
        + (HERE / "transformer.js").read_text()
        + "\n"
        + (V22 / "synth.js").read_text()
        + "\n"
        + (V23 / "runner.js").read_text()
        + "\n;"
        + (HERE / "app.js")
        .read_text()
        .replace("//__WORKFLOWS__", (HERE / "workflow-ui.js").read_text())
        .replace("//__POLICY__", (R / "policy.js").read_text())
        .replace("//__MEMORY__", (R / "memory.js").read_text())
    )
    if "</script" in js.lower():
        raise ValueError("An embedded script would close the HTML script tag")
    body = (
        (R / "index.html")
        .read_text()
        .replace("SenseLab 24", "SenseLab 26")
        .replace('class="version">24<', 'class="version">26<')
        .replace("discovery/v24", "discovery/v26")
        .replace(
            "Automatic mode uses",
            "Choose Workflow 25M for list and text operations separated by “then”. Begin with an input step such as “copy the numbers” or “trim each word”. End with “return the list” or another result. Automatic mode tries this writer first for four or more steps and can fall back to other writers. For shorter prompts the automatic setting uses",
        )
        .replace("__SCRIPT__", js.replace("SenseLab 24", "SenseLab 26"))
        .replace(
            '<option value="connected">',
            '<option value="workflow">Workflow 25M</option><option value="connected">',
        )
        .replace("Green blocks copy numbers", "Green blocks copy numbers or characters")
        .replace(
            '<script type="application/json" id="sl24">',
            '<script type="application/json" id="workflowWeights">'
            + payload(HERE / "workflow")
            + '</script><script type="text/plain" id="workflowWorker">'
            + (HERE / "workflow-worker.js").read_text()
            + '</script><script type="application/json" id="sl24">',
        )
        .replace("__TRANSFORMER__", payload(V25 / "policy"))
        .replace("__ARITY__", (R / "arity.json").read_text())
        .replace("__WORKER__", base64.b64encode(worker).decode())
        .replace(
            "__WASM__",
            base64.b64encode((micro / "micropython.wasm").read_bytes()).decode(),
        )
        .replace("__LICENSE__", html.escape(credits))
        .replace(
            "__MODEL__",
            base64.b64encode(gzip.compress(binary, mtime=0, compresslevel=5)).decode(),
        )
    )
    (out / "SenseLab26.html").write_text(body)
    if html_only:
        return
    with zipfile.ZipFile(out / "SenseLab26.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("SenseLab26/SenseLab26.html", body)
        for folder in [PREVIOUS, V22, V23, R, V25, HERE]:
            for f in sorted(folder.iterdir()):
                if (
                    f.is_file()
                    and f.suffix
                    in {".npz", ".json", ".js", ".py", ".md", ".txt", ".html", ".cjs"}
                    and "SenseLab2" not in f.name
                ):
                    z.write(f, "SenseLab26/discovery/" + folder.name + "/" + f.name)
    print("assembled", len(body))


if __name__ == "__main__":
    assemble(
        sys.argv[1] if len(sys.argv) > 1 else ".",
        sys.argv[2] if len(sys.argv) > 2 else V22,
    )
