"""Source-only builders. No evaluation prompts or test assertions enter training."""

from pathlib import Path
import ast, re, sys, random, json, hashlib
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent

# Shared by the English encoder in the Python and JS runtimes.
STOP = """a an the write create make build generate design python function program code method to please me could you can have i want need help of from in for on given that this find get calculate compute determine using returns return takes which your would implement show how should by do some takes called input as my and""".split()
NORMALIZE = {
    "nums": "number",
    "numeric": "number",
    "integer": "number",
    "digit": "digit",
    "int": "number",
    "integers": "number",
    "numbers": "number",
    "array": "list",
    "arrays": "list",
    "lists": "list",
    "sequence": "list",
    "values": "element",
    "value": "element",
    "elements": "element",
    "item": "element",
    "items": "element",
    "string": "text",
    "strings": "text",
    "char": "character",
    "chars": "character",
    "characters": "character",
    "dict": "dictionary",
    "dictionaries": "dictionary",
    "pairs": "pair",
    "words": "word",
    "tuples": "tuple",
    "digits": "digit",
    "biggest": "maximum",
    "largest": "maximum",
    "max": "maximum",
    "smallest": "minimum",
    "min": "minimum",
    "least": "minimum",
    "longest": "longest",
    "sum": "sum",
    "total": "sum",
    "add": "sum",
    "remove": "remove",
    "delete": "remove",
    "eliminate": "remove",
    "unique": "distinct",
    "duplicate": "duplicate",
    "duplicates": "duplicate",
    "whether": "if",
    "verify": "check",
    "test": "check",
    "contains": "contain",
    "exists": "contain",
    "reversed": "reverse",
    "sorting": "sort",
    "frequency": "count",
    "product": "product",
    "multiply": "product",
    "average": "mean",
    "calculate": "calculate",
    "convert": "convert",
    "change": "convert",
    "first": "first",
    "second": "second",
    "last": "last",
    "squared": "square",
    "squares": "square",
    "cubes": "cube",
    "positive": "positive",
    "rows": "row",
    "columns": "column",
    "indices": "index",
    "position": "index",
    "positions": "index",
    "substring": "substring",
    "repeated": "duplicate",
    "nth": "nth",
    "kth": "nth",
    "two": "2",
    "three": "3",
    "one": "1",
}


def features(prompt):
    q = re.sub(r"\b([123])\s*-?\s*d\b", r"\1d", prompt.lower())
    words = [
        NORMALIZE.get(w, w) for w in re.findall("[0-9]+d?|[a-z]+", q) if w not in STOP
    ]
    return (
        words
        + [" ".join(t) for t in zip(words, words[1:])]
        + ["~" + w[i : i + 4] for w in words if len(w) > 4 for i in range(len(w) - 3)]
    )


def pieces(c):
    ts = re.findall(
        r"\n *| ?[a-zA-Z_]\w*| ?\d+| ?(?:==|!=|\*\*|//|>=|<=|\+=|-=|\*=|:=)| ?.", c
    )
    if "".join(ts) != c:
        raise ValueError(c)
    return ts


def normalize(c):
    tree = ast.parse(c)
    if (
        not tree.body
        or len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
    ):
        return
    name = tree.body[0].name
    tree.body[0].name = "solve"
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == name:
            n.id = "solve"
    src = ast.unparse(tree) + "\n"
    if len(pieces(src)) > 110:
        return
    compile(src, "training", "exec")
    return src


def prior():
    sys.path.insert(0, str(ROOT.parent / "v23"))
    from skills import expressions
    from corpus import reductions

    for op in [expressions, reductions]:
        for qs, params, body in op():
            for q in qs[:6]:
                yield q, "def solve(" + params + "):\n    " + body.replace(
                    "\n", "\n    "
                ) + "\n"


def samples():
    from sequences import pairs as seq
    from strings import pairs as txt
    from numbers29 import pairs as num
    from transfer import pairs as grid

    for source, fn in [
        ("lists", seq),
        ("text", txt),
        ("math", num),
        ("prior", prior),
        ("grid", grid),
    ]:
        for q, c in fn():
            yield source, q, c


def build():
    rng = random.Random(2907)
    # Keep several phrasings per target, with a cap to avoid drowning out rare tasks.
    programs = defaultdict(set)
    counts = Counter()
    for source, q, c in samples():
        c = normalize(c)
        if not c or not features(q):
            continue
        programs[c].add(q.strip().lower())
        counts[source] += 1
    rows = []
    for c, qs in programs.items():
        qs = sorted(qs)
        rng.shuffle(qs)
        rows.extend((q, c) for q in qs[:8])
    rng.shuffle(rows)
    return rows, dict(counts)


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
