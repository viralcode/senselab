"""Compare Python and JavaScript inference on identical exported int8 weights."""

import sys, json, subprocess
from portable_qa import TinyQA, ROOT
from corpus import rows
from pathlib import Path

path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "qa.gz"
qa = TinyQA(path)
data = rows()
queries = [
    ("Who created heaven and earth?", 0),
    ("Who built the ship before the flood?", 75),
    ("When did they meet?", 16686),
    ("Where did he go?", 34213),
    ("How many days did it rain?", 55),
    ("What is the meaning of faith?", 143900),
    ("Who said it?", 185071),
    ("What is God’s name?", 183900),
]
cases = [(q, " ".join(data[i][4:])) for q, i in queries]
cases.append(("Who invented calculus?", "The café serves tea and bread with butter."))
script = """const read=require('./qa.js')(JSON.parse(require('zlib').gunzipSync(require('fs').readFileSync(process.argv[1]))));
console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(([q,line])=>read(q,line))))"""
got = json.loads(
    subprocess.check_output(
        ["node", "-e", script, str(path)], cwd=ROOT, input=json.dumps(cases).encode()
    )
)
diffs = []
for (q, line), js in zip(cases, got):
    py = qa.read(q, [line])[0]
    diffs.append(abs(py["margin"] - js["margin"]))
    assert js["text"] == py["text"] and diffs[-1] < 0.002, (q, py, js)
print(len(cases), "spans matched, max absolute score difference", max(diffs))
