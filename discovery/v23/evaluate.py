"""Re-run the v22 text-only benchmark on a standalone v23 HTML file."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from corpus import ROOT, V22

# isort: split
from benchmark import execute, predict, preload
from tasks import rows


def evaluate(data_path, html):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    dataset = [r for r in rows(data_path) if 11 <= r["task_id"] <= 510]
    assert len(dataset) == 500
    partitions = [dataset[i : i + 125] for i in range(0, len(dataset), 125)]

    def batch(group):
        prompts = [task["text"] for task in group]
        drafts = predict(html, prompts)
        assert len(drafts) == len(prompts)
        print("Finished batch", group[0]["task_id"], flush=True)
        return drafts

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = [draft for drafts in pool.map(batch, partitions) for draft in drafts]
    lib = preload()
    result = {
        str(row["task_id"]): execute(lib, code, row)
        for row, code in zip(dataset, outputs, strict=True)
    }
    baseline = json.loads((V22 / "benchmark.json").read_text())["SenseLab22.html"]
    by_task = baseline["by_task"]
    assert result.keys() == by_task.keys()
    gains = sum(v == "pass" and by_task[k] != "pass" for k, v in result.items())
    losses = sum(v != "pass" and by_task[k] == "pass" for k, v in result.items())
    report = {
        "baseline": baseline["totals"],
        "totals": dict(Counter(result.values())),
        "new_passes": gains,
        "lost_passes": losses,
    }
    print(report, flush=True)
    report["by_task"] = result
    (ROOT / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
