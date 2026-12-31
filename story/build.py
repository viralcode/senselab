"""Bundle for offline file:// use."""

from pathlib import Path
import re
import sys

html = Path("index.html").read_text()
for name in re.findall('<script src="(.*?)"></script>', html):
    script = Path(name).read_text()
    assert "</script" not in script.lower()
    html = html.replace(
        '<script src="' + name + '"></script>', "<script>\n" + script + "\n</script>"
    )
Path(sys.argv[1] if len(sys.argv) > 1 else "work/SenseLab-Story.html").write_text(html)
