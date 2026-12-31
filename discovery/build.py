"""Bundle for offline use without network requests."""

import re
import sys
from pathlib import Path

s = Path("index.html").read_text()
for name in re.findall('<script src="(.*?)"></script>', s):
    code = Path(name).read_text()
    assert "</script" not in code.lower()
    s = s.replace(
        f'<script src="{name}"></script>', "<script>\n" + code + "\n</script>"
    )
Path(sys.argv[1] if len(sys.argv) > 1 else "work/SenseLab-Relations.html").write_text(s)
