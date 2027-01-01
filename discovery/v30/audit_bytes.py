"""Measure exported byte keys without a confidence threshold. Never execute a mixture."""
import ast
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess

from byte_data import TASKS, source
from semantic_data import training_pairs

root = Path(__file__).parent
n = json.loads((root / "bytes.json").read_text())["byteTargets"]
pairs = random.Random(3019).sample(list(combinations(range(1, n + 1), 2)), 98)
# Instrument only our local writer source, leaving inference unchanged.
raw = subprocess.check_output(
    [
        "node",
        "-e",
        r"""
const fs=require('node:fs'),meta={arrays:{},words:[],tokens:[],bytes:require('./bytes.json')};
const src=fs.readFileSync('writer.js','utf8')
 .replace('    dialogue,','    probe: (i,j,p)=>emitBytes(unit(w["utf.keys"].slice(i*dims,(i+1)*dims).map((x,k)=>(1-p)*x+p*w["utf.keys"][j*dims+k])),true,false)?.code??null, dialogue,');
const out={};
new Function('module',src)(out);
const n=out.exports(meta);
const keys=Array.from({length:meta.bytes.byteTargets},(_,i)=>n.probe(i+1,i+1,0));
const mixes=JSON.parse(fs.readFileSync(0,'utf8')).flatMap(([i,j])=>[.2,.4,.6,.8].map(alpha=>n.probe(i,j,alpha)));
console.log(JSON.stringify({keys,mixes}));
""",
    ],
    cwd=root,
    input=json.dumps(pairs),
    text=True,
)
d = json.loads(raw)
targets = training_pairs()[2] + [source(k) for k in TASKS]


def bucket(s):
    if s is None:
        return "no_complete_draft"
    if s in targets:
        return "training_replay"
    try:
        ast.parse(s)
    except (ValueError, SyntaxError):
        return "new_invalid_syntax"
    return "new_parseable"


report = {
    "program_targets": len(targets),
    "unique_key_outputs": len(set(d["keys"]) - {None}),
    "exact_target_replay": sum(a == b for a, b in zip(d["keys"], targets)),
    "seed": 3019,
    "different_pairs": len(pairs),
    "mixture_weights": [0.2, 0.4, 0.6, 0.8],
    "mixtures": dict(Counter(map(bucket, d["mixes"]))),
}
print(report)
(root / "byte_audit.json").write_text(json.dumps(report, indent=2) + "\n")
