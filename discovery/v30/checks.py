"""Exercise the same neural adapters used in the offline studio."""
import json
import subprocess
from build import ROOT, load

payload = json.dumps(load()).encode()


def run(file, *args):
    return subprocess.check_output(
        ["node", str(ROOT / file), *args], input=payload, cwd=ROOT
    )


print(run("verify.cjs").decode().strip())
print(run("library_checks.cjs").decode().strip())
results = {}
for label, module in [("v29", "../v29/writer.js"), ("v30", "./writer.js")]:
    probes = json.loads(run("contrast.cjs", module))
    other = json.loads(run("additional.cjs", module))
    assert not any(r.get("error") for r in other)
    results[label] = {
        "rewordings": sum(r["learned"] for r in probes if r["equivalent"]),
        "different_requests_changed": sum(
            r["changed"] for r in probes if not r["equivalent"]
        ),
        "second_set_rewordings": sum(r["reworded"] for r in other),
        "second_set_different_requests_changed": sum(r["interference"] for r in other),
    }
print(results)
(ROOT / "lessons.json").write_text(json.dumps(results, indent=2) + "\n")
