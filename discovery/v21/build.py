from pathlib import Path
import sys, zipfile, json, html, gzip, base64, subprocess, tempfile
from export import pack
from data import R

nets = ["gate", "general", "practical", "algos", "arrays", "loops", "chains"]


def assemble(dest, modules):
    out = Path(dest).resolve()
    out.mkdir(exist_ok=True, parents=True)
    modules = Path(modules).resolve() / "node_modules"
    binary = pack(nets)
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "syntax.js"
        import os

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
    license = "Adapted from 30 seconds of code (https://github.com/30-seconds/30-seconds-of-python, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/), Keon (https://github.com/keon/algorithms) and TheAlgorithms contributors (https://github.com/TheAlgorithms/Python). Adaptations include excerpting, formatting and behavior changes.\n"
    for name in ["Keon-MIT.txt", "TheAlgorithms-MIT.txt", "CC-BY-4.0.txt"]:
        license += "\n" + (R / name).read_text()
    license += "\nBrowser parser\n"
    for name in ["common", "highlight", "lr", "python"]:
        license += (
            "\n@lezer/"
            + name
            + "\n"
            + (modules / "@lezer" / name / "LICENSE").read_text()
        )
    js = (
        parser
        + "\n"
        + (R / "decoder.js").read_text()
        + "\n"
        + (R / "app.js").read_text()
    )
    assert "</script" not in js.lower()
    body = (
        (R / "index.html")
        .read_text()
        .replace("__SCRIPT__", js)
        .replace("__LICENSE__", html.escape(license))
        .replace(
            "__MODEL__",
            base64.b64encode(gzip.compress(binary, mtime=0, compresslevel=5)).decode(),
        )
    )
    (out / "SenseLab21.html").write_text(body)
    with zipfile.ZipFile(out / "SenseLab21.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("SenseLab21/SenseLab21.html", body)
        for f in sorted(R.iterdir()):
            if (
                f.is_file()
                and f.suffix in {".npz", ".json", ".js", ".py", ".md", ".txt", ".html"}
                and "SenseLab21" not in f.name
            ):
                z.write(f, "SenseLab21/discovery/v21/" + f.name)
    print("assembled", len(body))


if __name__ == "__main__":
    assemble(
        sys.argv[1] if len(sys.argv) > 1 else ".",
        sys.argv[2] if len(sys.argv) > 2 else R,
    )
