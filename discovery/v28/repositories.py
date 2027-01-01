"""Build a pinned, project-disjoint corpus. Source archives are never executed."""

import ast, sys, random, tarfile, json, urllib.request
from pathlib import Path
from collections import Counter
from array import array

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v25"))
from corpus import Codec, digest, program, render

PROJECTS = {
    "numpy/numpy": (
        "v2.2.4",
        "011a9483768b14bb00c6dab1c666f6d86f95b23036eb1e4b2b65db700f98c9a3",
    ),
    "pandas-dev/pandas": (
        "v2.2.3",
        "19a2160b7fa82440ff3f1eb511331dcad354b3a8802072180472191664803356",
    ),
    "django/django": (
        "5.2",
        "25dd8b612f50bde9a395b370a2e7f6dd768ae125d92203781150aec672074d09",
    ),
    "scikit-learn/scikit-learn": (
        "1.6.1",
        "88c1816c89d2b27f2506d155e1195d71fc9d935bbe1968ce02b0e9ddd659b2ff",
    ),
    "pallets/flask": (
        "3.1.0",
        "2b362a35e92c72df6da86b4ca2fdc2bc86d667a79e8a1791dc5bda97f5cbb060",
    ),
}


def extract(folder, repo):
    tag, expected = PROJECTS[repo]
    p = folder / (repo.split("/")[1] + ".tar.gz")
    if not p.exists():
        urllib.request.urlretrieve(
            f"https://codeload.github.com/{repo}/tar.gz/refs/tags/{tag}", p
        )
    if digest(p) != expected:
        raise ValueError(repo)
    with tarfile.open(p, mode="r|gz") as tar:
        for f in tar:
            if (
                not f.isfile()
                or not f.name.endswith(".py")
                or f.size > 500000
                or any(
                    k in f.name.lower()
                    for k in [
                        "vendor",
                        "third_party",
                        "fixtures",
                        "migration",
                        "auth",
                        "signing",
                        "crypto",
                        "security",
                        "password",
                        "hashers",
                        "csrf",
                    ]
                )
            ):
                continue
            try:
                tree = ast.parse(tar.extractfile(f).read())
            except (SyntaxError, ValueError):
                continue
            functions = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.end_lineno - n.lineno <= 45
            ]
            names = {n.name for n in functions}
            for n in functions:
                doc = ast.get_docstring(n)
                if doc is not None:
                    n.body = n.body[1:]
                if not n.body or n.name.startswith("__"):
                    continue
                n.decorator_list = []
                code = ast.unparse(n) + "\n"
                if not 38 <= len(code) <= 900 or any(
                    k in code.lower()
                    for k in [
                        "password",
                        "secret",
                        "crypto",
                        "subprocess",
                        "exec(",
                        "eval(",
                        "socket",
                        "token_url",
                        "private_key",
                        "os.system",
                        "http://",
                        "https://",
                    ]
                ):
                    continue
                calls = sorted(
                    {
                        c.func.id
                        for c in ast.walk(n)
                        if isinstance(c, ast.Call)
                        and isinstance(c.func, ast.Name)
                        and c.func.id in names - {n.name}
                    }
                )
                prompt = " ".join((doc or n.name.replace("_", " ")).split())[:105]
                if calls:
                    prompt += " calls " + ", ".join(calls[:3])
                yield prompt, code, bool(calls)


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "data"
    out.mkdir(exist_ok=False)
    counts = Counter()
    rows = []
    test = []
    seen = set()
    for repo in PROJECTS:
        for q, c, linked in extract(folder, repo):
            if c in seen:
                continue
            seen.add(c)
            (test if repo == "pallets/flask" else rows).append((q, c))
            counts[repo] += 1
            if linked and repo != "pallets/flask":
                counts["with_call_context"] += 1
        print(repo, counts[repo], flush=True)
    rng = random.Random(2843)
    workflows = [render(program(i)) for i in rng.sample(range(10000000), 4500)]
    rows += workflows
    rng.shuffle(rows)
    codec = Codec.create(rows, limit=1800)
    (out / "vocab.json").write_text(json.dumps(codec.words))
    (out / "heldout.json").write_text(json.dumps(test))
    ids = array("H")
    idx = array("I")
    if sys.byteorder != "little":
        raise RuntimeError("Requires little endian")
    targets = 0
    for q, c in rows:
        tokens, start = codec.row(q, c)
        idx.extend([len(ids), start])
        ids.extend(tokens)
        targets += len(tokens) - start - 1
    files = {}
    for suffix, buf in [("ids", ids), ("idx", idx)]:
        p = out / ("block-000." + suffix)
        p.write_bytes(buf.tobytes())
        files[p.name] = digest(p)
    stats = dict(rows=len(rows), tokens=len(ids), targets=targets, legacy_rows=0)
    report = dict(
        **stats,
        projects=counts,
        workflow_rows=len(workflows),
        vocab_sha256=digest(out / "vocab.json"),
        blocks=[dict(**stats, stem="block-000", sha256=files)],
    )
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
