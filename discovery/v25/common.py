import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V24 = ROOT.parent / "v24"
sys.path.insert(0, str(V24))
