import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V25 = ROOT.parent / "v25"
sys.path.insert(0, str(V25))
sys.path.insert(1, str(ROOT.parent / "v24"))
