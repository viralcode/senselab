"""Package the new language model with the v26 offline writer artifacts."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from env27 import ROOT, V26


def once(body, old, new):
    if body.count(old) != 1:
        raise ValueError(f"Unexpected version of the v26 shell near {old[:60]!r}")
    return body.replace(old, new)


def render(base):
    body = base.read_text()
    if "SenseLab 26 · Python writer" not in body:
        raise ValueError("Expected an unmodified v26 build")
    meta = (ROOT / "encoder.json").read_text()
    if "</script" in meta.lower():
        raise ValueError("Unexpected script terminator")
    old = (V26 / "workflow-worker.js").read_text()
    worker = once(
        old,
        "let decoder;",
        "let decoder;\nconst translate=createTranslator(" + meta + ");",
    )
    start = worker.index("    const parts = data.prompt")
    end = worker.index("    let source", start)
    worker = (
        worker[:start]
        + "    const parts = instructions(data.prompt, translate);\n"
        + worker[end:]
    )
    worker = once(
        worker, "const [text, value] = normalize(part);", "const [text, value] = part;"
    )
    worker = once(
        worker,
        "source, trace, worst, clauses: parts.length",
        'source, trace, worst, clauses: parts.length, steps: parts.map(([text,value])=>text.replace("@1@", value))',
    )
    body = once(body, old, (ROOT / "english.js").read_text() + "\n" + worker)
    body = body.replace("SenseLab 26", "SenseLab 27").replace(
        "discovery/v26", "discovery/v27"
    )
    body = once(body, 'class="version">26<', 'class="version">27<')
    body = once(
        body,
        '<p id="notice"',
        '<div id="meaning" hidden><b>How I understood your request</b><ol id="steps"></ol></div><p id="notice"',
    )
    body = once(
        body,
        "</style>",
        """
    #meaning{background:#f1f7ff;color:#193573;margin:6px 20px;padding:14px 18px;border-radius:12px;font-size:14px}
    #steps{margin:8px 0 0;padding-left:22px;line-height:1.6}#steps li::marker{color:#345bd0;font-weight:bold}
    </style>""",
    )
    body = once(
        body, "function reset() {", 'function reset() {\n    $("meaning").hidden=true;'
    )
    body = once(
        body,
        'if (r.name === "workflow") {',
        """$("meaning").hidden = r.name!=="workflow";
    if (r.name === "workflow") {
      $("steps").replaceChildren(...r.steps.map(s=>{
        const li=document.createElement("li");
        li.textContent=s;
        return li;
      }));""",
    )
    body = once(
        body,
        "The 25.1M-parameter SenseLab Transformer decoded ",
        "A local neural encoder rephrased your instructions. The 25.1M-parameter SenseLab Transformer decoded ",
    )
    body = once(
        body, "length >= 4;\n      let drafts;", "length >= 3;\n      let drafts;"
    )
    body = once(body, "first for four or more steps", "first for three or more steps")
    body = once(
        body,
        "const samples = [",
        """const samples = [
    ["25M · Plain English","Begin with a list of numbers then retain the numbers above 5 then return their sum","[[2,5,8,11]]","19"],
    ["25M · Reworded","Start with the numbers then add 13 to each then keep numbers above 13 then total the results","[[-2,0,4,7]]","37"],""",
    )
    # Automatic routing can use a legacy writer, but never silently ignore a
    # rejected negation or a conflicting direction.
    body = once(
        body,
        "if (workflow) throw err;",
        "if (workflow || /Unsupported negative|Conflicting directions/.test(err.message)) throw err;",
    )
    body = once(
        body,
        "render(q, primary);",
        """render(q, primary);
      if(automatic && primary.name !== "workflow") {
        $("notice").textContent = "The workflow writer declined. An earlier model generated this draft. " + $("notice").textContent;
      }""",
    )
    return body


def build(out, base, modules, html_only):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if not base:
            subprocess.run(
                [sys.executable, str(V26 / "build.py"), tmp, str(modules)], check=True
            )
            base = Path(tmp) / "SenseLab26.html"
        doc = render(base)
    file = out / "SenseLab27.html"
    file.write_text(doc)
    if html_only:
        return
    with zipfile.ZipFile(
        out / "SenseLab27.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as archive:
        archive.write(file, "SenseLab27/" + file.name)
        for n in range(21, 28):
            folder = ROOT.parent / f"v{n}"
            for p in sorted(folder.iterdir()):
                if (
                    p.is_file()
                    and p.suffix
                    in {".npz", ".json", ".js", ".py", ".md", ".txt", ".html", ".cjs"}
                    and not p.name.startswith("SenseLab")
                ):
                    archive.write(
                        p, "SenseLab27/discovery/" + folder.name + "/" + p.name
                    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("dest", type=Path)
    args.add_argument(
        "--base", type=Path, help="Optional local copy of the unmodified v26 HTML"
    )
    args.add_argument("--modules", type=Path, default=ROOT.parent / "v22")
    args.add_argument("--html-only", action="store_true")
    a = args.parse_args()
    build(a.dest, a.base, a.modules, a.html_only)
