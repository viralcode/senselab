"""Check exact target matches among first responses without storing benchmark code."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v23"))
from reviewer import SOURCES, shared

sys.path.insert(0, str(ROOT.parent / "v24"))
# isort: split
from examples24 import records


def run():
    data = json.loads((ROOT / "benchmark.json").read_text())
    sources = {**SOURCES, "chains": shared.chains.chain_pairs}
    del sources["arrays"]
    texts = {code for generator in sources.values() for _, code in generator()}
    arr = shared.data.arrays
    texts.update(
        arr.source(*spec) for spec in arr.programs() if spec not in arr.EXCLUDE
    )
    prior = len(texts)
    assert prior == 3092
    texts.update(code for _, code in records())
    digests = {hashlib.sha256(c.encode()).hexdigest() for c in texts}
    seen = [k for k, s in data["output_sha256"].items() if s in digests]
    novel_wins = [
        k for k, v in data["by_task"].items() if v == "pass" and k not in seen
    ]
    print("Number of exact matches", len(seen), "unmatched wins", novel_wins)
    result = {
        "prior_unique_targets": prior,
        "all_unique_targets": len(texts),
        "first_output_matches": len(seen),
        "unmatched_pass_ids": novel_wins,
    }
    (ROOT / "overlap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
