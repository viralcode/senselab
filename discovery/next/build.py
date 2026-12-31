"""Bundle the browser app with both real checkpoints. No web requests needed."""

from pathlib import Path
import sys, re

root = Path(__file__).resolve().parent


def inline(m):
    source = (root / m.group(1)).read_text()
    assert "</script" not in source.lower()
    return "<script>\n" + source + "\n</script>"


html = re.sub(
    r'<script src="([^"]+)"></script>', inline, (root / "index.html").read_text()
)
Path(sys.argv[1]).write_text(html)
