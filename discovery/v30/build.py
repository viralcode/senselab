"""Build the offline Studio with v29's checkpoint, runtime and licenses."""
import ast
import base64
import hashlib
import json
import sys
import subprocess
import zipfile
from html import escape
from pathlib import Path
from program_overlap import fingerprint_table

ROOT = Path(__file__).resolve().parent
V29 = ROOT.parent / "v29"
sys.path.insert(0, str(V29))
from runner29 import markup


def load(include_instruction=True):
    meta = json.loads((V29 / "writer29.json").read_text())
    meta["arrays"] = {}
    with zipfile.ZipFile(V29 / "writer29.npz") as z:
        for name in z.namelist():
            data = z.read(name)
            if data[:8] != b"\x93NUMPY\x01\x00":
                raise ValueError("Expected v1 .npy array")
            start = 10 + int.from_bytes(data[8:10], "little")
            header = ast.literal_eval(data[10:start].decode())
            if header["fortran_order"] or header["descr"] not in ("|i1", "<f4"):
                raise ValueError("Unexpected array layout")
            meta["arrays"][name[:-4]] = base64.b64encode(data[start:]).decode()
    extension = ROOT / "instruction.json"
    if include_instruction:
        meta["instruction"] = json.loads(extension.read_text())
        meta["api"] = json.loads((ROOT / "api.json").read_text())
        meta["standard"] = json.loads((ROOT / "stdlib.json").read_text())
        original = (ROOT / "bytes.json").read_text()
        meta["bytes"] = json.loads(original)
        meta["selection"] = json.loads((ROOT / "selection.json").read_text())
        if meta["selection"]["parent"] != hashlib.sha256(original.encode()).hexdigest():
            raise ValueError("Refit train_selection.py against the current bytes.json")
        meta["binding"] = json.loads((ROOT / "binding.json").read_text())
        meta["semantic"] = json.loads((ROOT / "semantic.json").read_text())
    return meta


def load_studio():
    meta = load()
    meta["dialogue"] = json.loads((ROOT / "dialogue.json").read_text())
    meta["reader"] = json.loads((ROOT / "reader.json").read_text())
    raw = (ROOT / "passage.json").read_bytes()
    report = json.loads((ROOT / "passage_trials.json").read_text())
    if hashlib.sha256(raw).hexdigest() != report["sha256"]:
        raise ValueError("Use passage.json and passage_trials.json from the same run")
    meta["passage"] = json.loads(raw)
    raw = (ROOT / "program.json").read_bytes()
    report = json.loads((ROOT / "program_fit.json").read_text())
    if hashlib.sha256(raw).hexdigest() != report["sha256"]:
        raise ValueError("Use program.json and program_fit.json from the same run")
    meta["program"] = json.loads(raw)
    meta["program"]["negative_only"] = report.get("negative_only", [])
    if meta["dialogue"]["parent"] != meta["selection"]["parent"]:
        raise ValueError("Refit train_dialogue.py against the current bytes.json")
    return meta


def build(out):
    files = [
        ROOT / "selection.js",
        ROOT / "writer.js",
        V29 / "revisions.js",
        ROOT / "brackets.js",
        ROOT / "constraints.js",
        ROOT / "induction.js",
        ROOT / "experience.js",
        ROOT / "file-tools.js",
        ROOT / "compose.js",
        ROOT / "chat_tools.js",
        ROOT / "passage.js",
        ROOT / "program.js",
        ROOT / "overlap.js",
        ROOT / "conversation.js",
        ROOT / "chat.js",
        ROOT / "studio.js",
    ]
    js = "\n".join(p.read_text() for p in files)
    if "</script" in js.lower():
        raise ValueError("Unexpected script tag")
    model = load_studio()
    payload = json.dumps(model, separators=(",", ":")).replace("<", "\\u003c")
    fitted = subprocess.check_output(
        ["node", str(ROOT / "fit.cjs")], input=payload, text=True
    )
    adapters = json.dumps(json.loads(fitted)).replace("<", "\\u003c")
    app = (ROOT / "studio.html").read_text() + (
        '<details class="card"><summary>Python runtime licenses</summary><pre class="license">'
        + escape((V29 / "PYTHON-NOTICES.txt").read_text())
        + escape((ROOT / "STDLIB-NOTICE.txt").read_text())
        + "</pre></details>"
    )
    runtime = (
        markup(ROOT)
        + '<script type="application/json" id="fingerprints29">'
        + json.dumps(fingerprint_table(model["program"]))
        + "</script>"
        + '<script type="application/json" id="starter29">'
        + adapters
        + "</script>"
        + '<script type="application/json" id="model29">'
        + payload
        + "</script><script>\n(()=>{\n"
        + js
        + "\n})();</script>"
    )
    shell = (
        (ROOT / "shell.html")
        .read_text()
        .replace("__CHAT__", (ROOT / "chat.html").read_text())
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "SenseLab30-Studio.html").write_text(
        shell.replace("__STUDIO__", app).replace("__RUNTIME__", runtime)
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist")
