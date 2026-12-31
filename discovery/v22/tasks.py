"""Train on the public MBPP training partition only. Test tasks never enter the model."""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

from shared import R, data, fit

URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
CHECKSUM = "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"


def rows(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected MBPP revision")
    return [json.loads(line) for line in raw.splitlines()]


def select(path):
    selected = []
    for r in rows(path):
        if not 601 <= r["task_id"] <= 974:
            continue
        prompt = r["text"].strip()
        if re.search(
            "cipher|encrypt|decrypt|password|private key|malware|factorization|exploit",
            prompt,
            re.IGNORECASE,
        ):
            continue
        try:
            tree = ast.parse(r["code"])
            code = ast.unparse(tree) + "\n"
            compile(code, "sample", "exec")
        except (SyntaxError, ValueError, TypeError) as exc:
            print(f"Skipping invalid MBPP task {r['task_id']} ({exc})", file=sys.stderr)
            continue
        if not any(isinstance(n, ast.FunctionDef) for n in tree.body):
            continue
        if len(data.pieces(code)) > 180:
            continue
        if re.search(
            r"\b(eval|exec|open|os|sys|subprocess|pickle|input|__import__|socket)\b",
            code,
        ):
            continue
        selected.append({"id": r["task_id"], "question": prompt, "code": code})
    (R / "training.json").write_text(json.dumps(selected, indent=2) + "\n")


def pairs():
    for row in json.loads((R / "training.json").read_text()):
        q = row["question"]
        s = row["code"]
        short = re.sub(
            r"^write a (?:python )?function (?:to |that )?", "", q, flags=re.IGNORECASE
        ).rstrip(".")
        name = re.search(r"def (\w+)", s)[1].replace("_", " ")
        brief = re.sub(
            r"\b(a|an|the|of|in|to|from|given|using|list of|find|return|which|for|is|whether|check)\b",
            "",
            short,
            flags=re.IGNORECASE,
        )
        for variant in [
            q,
            short,
            brief,
            name,
            "please " + short,
            "implement " + name + " in python",
            "how do i " + short,
            "write code to " + brief,
            "create a function to " + short,
            "can you " + short,
            "python " + brief,
            "show me how to " + short,
        ]:
            yield " ".join(variant.split()), s


if __name__ == "__main__":
    if len(sys.argv) > 1:
        select(sys.argv[1])

    fit("tasks", pairs(), 32, 224, 160, 24, 10, 32, threads=4, lr=0.004)
