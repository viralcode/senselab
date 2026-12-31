"""Assemble a desktop distribution without datasets, external weights, keys or local history."""

from pathlib import Path
import zipfile, sys

root = Path(__file__).resolve().parent
files = (
    """start.py requirements.txt models.sha256 fetch.py app.py language.py adapter.py
memory.py beliefs.py relations.py ui.js index.html projection.safetensors
beliefs.safetensors decoder.safetensors""".split()
)
readme = """SenseLab 13 | Jijo John | jijojohn.me

Unzip the entire folder first. From the extracted SenseLab13 directory, open
a terminal and run the launcher with Python 3.11 or 3.12.

macOS or Linux
    python3.12 start.py

Windows
    py -3.12 start.py

The first run downloads two language models and installs dependencies in a
local virtual environment. Allow several GB of free disk space and keep the
terminal open. The app opens in your browser. Press Ctrl+C to stop it.
To run without saving experiences, append --db :memory: to the command.

Try Fill example, Save experience and Generate answers. The three rows
compare an evidence graph, conventional retrieval and the language model
alone. Scores are model outputs, not verified facts. A misleading source
can cause a wrong answer. The server saves history in plain local SQLite
under work/private-v13.sqlite. Use example data.

See https://github.com/viralcode/senselab/tree/main/discovery/v13 for the
research code and measured limitations.
"""
with zipfile.ZipFile(sys.argv[1], "w", compression=zipfile.ZIP_DEFLATED) as out:
    out.writestr("SenseLab13/START.txt", readme)
    out.writestr(
        "SenseLab13/start.py",
        "import runpy, pathlib\nrunpy.run_path(str(pathlib.Path(__file__).resolve().parent / 'app' / 'start.py'),run_name='__main__')\n",
    )
    for name in files:
        out.write(root / name, "SenseLab13/app/" + name)
    for name in ["input.js", "predict.js", "adapted.js"]:
        out.write(root.parent / "next" / name, "SenseLab13/next/" + name)
