import base64
import gzip
import html
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from export import pack
from shared import PREVIOUS, R


def assemble(dest, modules):
    out = Path(dest).resolve()
    out.mkdir(exist_ok=True, parents=True)
    modules = Path(modules).resolve() / "node_modules"
    binary = pack()
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "syntax.js"

        subprocess.run(
            [
                str(modules / ".bin/esbuild"),
                str(R / "parser.js"),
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
    credits += "\nMicroPython\n" + (R / "MicroPython-MIT.txt").read_text()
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
        + (R / "worker.js").read_bytes()
    )
    js = (
        parser
        + "\n"
        + (R / "decoder.js").read_text()
        + "\n"
        + (R / "synth.js").read_text()
        + "\n"
        + (R / "runner.js").read_text()
        + "\n;"
        + (R / "app.js").read_text()
    )
    if "</script" in js.lower():
        raise ValueError("An embedded script would close the HTML script tag")
    body = (
        (R / "index.html")
        .read_text()
        .replace("__SCRIPT__", js)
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
    (out / "SenseLab22.html").write_text(body)
    with zipfile.ZipFile(out / "SenseLab22.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("SenseLab22/SenseLab22.html", body)
        for folder in [PREVIOUS, R]:
            for f in sorted(folder.iterdir()):
                if (
                    f.is_file()
                    and f.suffix
                    in {".npz", ".json", ".js", ".py", ".md", ".txt", ".html", ".cjs"}
                    and "SenseLab2" not in f.name
                ):
                    z.write(f, "SenseLab22/discovery/" + folder.name + "/" + f.name)
    print("assembled", len(body))


if __name__ == "__main__":
    assemble(
        sys.argv[1] if len(sys.argv) > 1 else ".",
        sys.argv[2] if len(sys.argv) > 2 else R,
    )
