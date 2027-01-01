"""Compare export sizes using the same training examples and seed."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from build import ROOT
from learning_eval import main as evaluate_phrases
from reasoning_eval import main as evaluate_plans


def main():
    results = {}
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "extension.json"
        for arch in ("wide", "narrow", "shared"):
            print(arch, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "train_bytes.py"),
                    "--variant",
                    arch,
                    "--out",
                    str(output),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            extension = json.loads(output.read_text())
            test = evaluate_phrases(extension, workflows=True)
            recurrent = evaluate_plans(extension)
            results[arch] = dict(
                added_parameters=extension["parameters"],
                feature_vectors=len(set(extension["slots"])),
                replay_of_35=test["byte_training_replay"]["exact"],
                functions_of_20=test["byte_tasks"]["after"],
                additional_of_96=test["new_workflows"]["after"],
                earlier_of_96=recurrent["wording"]["current"],
            )
            if arch == "shared":
                results[arch]["matches_export"] = extension == json.loads(
                    (ROOT / "bytes.json").read_text()
                )
    (ROOT / "capacity_report.json").write_text(json.dumps(results, indent=2) + chr(10))
    print(results)


if __name__ == "__main__":
    main()
