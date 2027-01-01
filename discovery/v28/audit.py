"""Count coverage of packed training rows and detect copied targets in submitted drafts."""

import sys, json, hashlib
from pathlib import Path
import numpy as np
import repositories
from stream import Stream


def run(folder):
    stream = Stream(folder, 256, 2501)
    ids, idx = stream.blocks[0]
    plan = json.loads(Path("progress.json").read_text())
    assert stream.fingerprint == plan["plan"]["fingerprint"]
    windows = np.random.default_rng(2501).permutation(stream.size)[: plan["cursor"]]
    used = np.zeros(stream.size, dtype=bool)
    used[windows] = True
    hashes = set()
    touched = whole = 0
    for (start, at), end in zip(idx, np.r_[idx[1:, 0], len(ids)]):
        text = stream.codec.decode(ids[start + at + 1 : end - 1])
        hashes.add(hashlib.sha256(text.encode()).hexdigest())
        coverage = used[(start + at) // 256 : (end - 2) // 256 + 1]
        touched += int(coverage.any())
        whole += int(coverage.all())
    report = dict(
        pretraining_rows_with_targets_seen=touched,
        rows_with_all_targets_seen=whole,
        unique_corpus_outputs=len(hashes),
    )
    for name in ["direct", "mixed"]:
        results = json.loads(Path(name + "-results.json").read_text())
        rows = results["mbpp"]["results"]
        copies = [
            item
            for item in rows
            if item["sha256"] in hashes or item["instruction_match"]
        ]
        wins = [
            item["task"]
            for item in rows
            if item["outcome"] == "pass" and item not in copies
        ]
        report[name] = dict(copies=len(copies), unmatched_passes=wins)
        for variant in ["combined", "wording"]:
            report[name][variant + "_copies_in_base_corpus"] = sum(
                hashlib.sha256(r["code"].encode()).hexdigest() in hashes
                for r in results[variant]["outputs"]
            )
    print(report)
    Path("audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
