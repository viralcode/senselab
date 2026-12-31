"""Cross-check published per-task reports and produce a concise result matrix."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = [
    "dense",
    "independent",
    "stopped",
    "connected",
    "adapted",
    "dense_adapted",
    "pilot",
]
COLUMNS = ["eval", "paraphrase", "transfer"]


def read(key):
    return json.loads((ROOT / (key + ".json")).read_text())


def report():
    if not __debug__:
        raise RuntimeError("Assertions required for report validation.")
    first = read("benchmark")
    earlier = json.loads((ROOT.parent / "v23/benchmark.json").read_text())
    assert first["baseline"] == earlier["totals"]
    assert Counter(first["by_task"].values()) == first["totals"]
    assert (
        first["output_sha256"].keys()
        == earlier["by_task"].keys()
        == first["by_task"].keys()
    )
    gains = [
        k
        for k, s in first["by_task"].items()
        if s == "pass" and earlier["by_task"][k] != "pass"
    ]
    losses = [
        k
        for k, s in first["by_task"].items()
        if s != "pass" and earlier["by_task"][k] == "pass"
    ]
    assert len(gains) == first["new_passes"] and len(losses) == first["lost_passes"]
    questions = {}
    matrix = {}
    for name in WEIGHTS:
        metadata = read(name)
        result = {
            "parameters": metadata["parameters"],
            "epochs_in_stage": len(metadata["history"]),
        }
        for key in COLUMNS:
            record = read(name + "-" + key)
            prompts = [r["prompt"] for r in record["results"]]
            assert len(set(prompts)) == len(prompts) == 60
            assert questions.setdefault(key, prompts) == prompts
            assert record["passed"] == sum(
                r["status"] == "pass" for r in record["results"]
            )
            result[key] = record["passed"]
        matrix[name] = result
    data = {
        "checks_per_question": 15,
        "questions_per_column": 60,
        "raw_models": matrix,
        "browser_mbpp": first["totals"],
        "gained": gains,
        "lost": losses,
        "overlap": read("overlap"),
    }
    print(json.dumps(data, indent=2))
    (ROOT / "results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    report()
