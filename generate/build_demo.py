"""Create a single local-file HTML build. No server or internet access needed."""

import sys
from pathlib import Path

html = Path("index.html").read_text()
for name in ["engine.js", "checkpoint.js", "app.js"]:
    code = Path(name).read_text()
    assert "</script" not in code.lower()
    html = html.replace(f'<script src="{name}"></script>', f"<script>\n{code}\n</script>")
Path(sys.argv[1] if len(sys.argv) > 1 else "SenseLab-Generate.html").write_text(html)
