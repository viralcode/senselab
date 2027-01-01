"""Run the JS shipped to the browser, including the two quantized dialogue components."""
import json
import subprocess
from build import ROOT, load_studio

meta = load_studio()
result = subprocess.check_output(
    ["node", "chat_eval.cjs"], cwd=ROOT, input=json.dumps(meta), text=True
)
report = json.loads(result)
print(json.dumps(report, indent=2, ensure_ascii=False))
(ROOT / "chat_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n"
)
