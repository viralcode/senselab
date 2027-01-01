"""Build an offline semantic search index from the installed Python standard library."""
import sys, json, inspect, importlib, keyword, re, base64
from pathlib import Path
import torch

torch.set_num_threads(3)
root = Path(__file__).resolve().parent
modules = "math statistics calendar bisect heapq itertools functools collections operator textwrap string unicodedata re difflib pprint fractions decimal colorsys json csv html urllib.parse datetime numbers cmath random array".split()
docs = []
for name in modules:
    mod = importlib.import_module(name)
    for symbol, obj in inspect.getmembers(mod):
        if (
            symbol.startswith("_")
            or keyword.iskeyword(symbol)
            or not (inspect.isbuiltin(obj) or inspect.isfunction(obj))
        ):
            continue
        if not getattr(obj, "__module__", "") in {
            name,
            "_" + name,
            "_bisect",
            "_heapq" if name == "heapq" else name,
        }:
            continue
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        params = [p for p in sig.parameters.values() if p.default is p.empty]
        if not params or any(
            p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            or p.name == name.split(".")[0]
            for p in params
        ):
            continue
        summary = " ".join((inspect.getdoc(obj) or "").split("\n\n")[0].split())[:260]
        if summary:
            docs.append(
                dict(
                    module=name, name=symbol, args=[p.name for p in params], doc=summary
                )
            )
stop = "the and an for at of to in or by a on with return returns from as is if be its that it this are can a function python given get find compute write me which value values using program code use".split()


def tokens(text):
    return [
        t for t in re.findall("[a-z]+", text.lower()) if t not in stop and len(t) > 1
    ]


bags = [
    tokens(d["doc"]) + tokens(d["name"] + " " + d["module"] + " " + d["name"])
    for d in docs
]
vocab = sorted(set(t for ts in bags for t in ts))
x = torch.zeros(len(bags), len(vocab))
for i, ts in enumerate(bags):
    for term in ts:
        x[i, vocab.index(term)] += 1
idf = ((1 + len(docs)) / (1 + (x > 0).sum(0))).log() + 1
x = torch.nn.functional.normalize(x * idf)
u, s, vh = torch.linalg.svd(x, full_matrices=False)


def pack(a):
    a = torch.nn.functional.normalize(a)
    return base64.b64encode((a * 127).round().to(torch.int8).numpy().tobytes()).decode()


rank = 40
payload = dict(
    docs=docs,
    stop=stop,
    vocab=vocab,
    idf=idf.mul(100).round().int().tolist(),
    rank=rank,
    terms=pack(vh[:rank].T),
    vectors=pack(u[:, :rank] * s[:rank]),
)
(root / "stdlib.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")
license_text = Path(
    sys.base_prefix, "lib", "python%d.%d" % sys.version_info[:2], "LICENSE.txt"
).read_text()
(root / "STDLIB-NOTICE.txt").write_text(
    "API summaries and names derived from CPython "
    + sys.version.split()[0]
    + ".\nSource https://github.com/python/cpython/tree/v"
    + sys.version.split()[0]
    + "\nThe index shortens the first documentation paragraph and encodes term relationships using a low-rank matrix.\n\n"
    + license_text
)
print(
    len(docs),
    len(vocab),
    len(set(r["module"] for r in docs)),
    rank * (len(docs) + len(vocab)),
)
