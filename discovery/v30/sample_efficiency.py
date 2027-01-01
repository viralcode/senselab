"""Refit the small extension for three description budgets and three seeds."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean
from build import ROOT
from learning_eval import main as measure
from byte_data import TASKS


def main():
    curve = []
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "extension.json"
        for n in (1, 2, 4):
            results = []
            for seed in (3067, 3068, 3069):
                print(f"Up to {n} descriptions, seed {seed}", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "train_bytes.py"),
                        "--descriptions",
                        str(n),
                        "--seed",
                        str(seed),
                        "--out",
                        str(out),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                extension = json.loads(out.read_text())
                score = measure(extension)
                row = dict(
                    seed=seed,
                    correct=score["byte_tasks"]["after"],
                    regressions=score["byte_tasks"]["regressions"],
                    replay=score["byte_training_replay"]["exact"],
                )
                if n == 4 and seed == 3067:
                    row["matches_export"] = extension == json.loads(
                        (ROOT / "bytes.json").read_text()
                    )
                results.append(row)
            curve.append(
                dict(
                    max_descriptions=n,
                    new_descriptions=sum(
                        min(n, len(v[0].split("|"))) for v in TASKS.values()
                    ),
                    encoder_rows=extension["rows"],
                    added_parameters=extension["parameters"],
                    mean_correct=mean(item["correct"] for item in results),
                    runs=results,
                )
            )
    (ROOT / "efficiency_report.json").write_text(json.dumps(curve, indent=2) + chr(10))
    print(curve)


if __name__ == "__main__":
    main()
