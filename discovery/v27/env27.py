import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V26 = ROOT.parent / "v26"
sys.path.insert(0, str(V26))
