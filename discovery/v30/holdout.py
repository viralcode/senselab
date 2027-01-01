"""Additional phrasing and matrix retention checks, separate from development."""
import json
import subprocess
from build import ROOT, load
from evaluate import check, tasks
from transfer import grid

# Same semantics with changed wording. No expected outputs go to the decoder.
alternatives = {
    "keep positive numbers": "retain only numbers greater than zero",
    "remove zeros from list": "drop all zero entries",
    "reverse a list": "reverse the order of the numbers",
    "remove duplicate values": "keep one copy of each value in original order",
    "sort numbers ascending": "order numbers from lowest to highest",
    "sort numbers in descending order": "sort largest first",
    "double each number": "multiply every number by two",
    "square each number": "square each value",
    "take absolute values": "get the magnitude of each integer",
    "keep the first three elements": "keep the first 3 items",
    "remove negative numbers": "discard values below zero",
    "multiply each value by 3": "multiply every item by 3",
    "sum the list": "add up all items",
    "count distinct elements": "how many different numbers are there",
    "find the minimum": "get the smallest number",
    "get the largest number": "find the maximum value",
    "count even numbers": "how many even integers",
    "reverse the list": "return the entries in reverse order",
}
suite = {
    " then ".join(alternatives[s] for s in q.split(" then ")): y for q, y in tasks()
}
matrix = {"take " + " then ".join(parts): code for parts, code, _ in grid(True)}
req = json.dumps(dict(meta=load(), prompts=list(suite) + list(matrix))).encode()
rows = json.loads(
    subprocess.check_output(["node", str(ROOT / "compare.cjs")], input=req)
)
report = {}
for key in ["before", "after", "taught"]:
    report[key] = {
        "reworded_pass": sum(
            check(r[key], suite[r["q"]]) == "pass" for r in rows if r["q"] in suite
        ),
        "matrix_exact": sum(r[key] == matrix[r["q"]] for r in rows if r["q"] in matrix),
    }
report.update(matrix_total=len(matrix), reworded_total=len(suite))
print(report)
(ROOT / "holdout.json").write_text(json.dumps(report, indent=2) + "\n")
