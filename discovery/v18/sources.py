"""Recreate the open-source examples from two pinned archives without importing them."""

import ast, json, zipfile, re, hashlib
from urllib.request import urlopen
from pathlib import Path

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "work/v18"
W.mkdir(parents=True, exist_ok=True)


def archive(repo, commit, name, licensepath, out):
    path = W / name
    if not path.exists():
        path.write_bytes(
            urlopen(
                f"https://codeload.github.com/{repo}/zip/{commit}", timeout=90
            ).read()
        )
    z = zipfile.ZipFile(path)
    assert z.comment.decode() == commit
    prefix = z.namelist()[0]
    read = lambda n: z.read(prefix + n).decode("utf-8")
    (ROOT / out).write_text(read(licensepath).rstrip() + "\n")
    return read, f"https://github.com/{repo}/blob/{commit}/"


manifest = []


def record(key, source, url, title, desc, code, aliases, example):
    m = ast.parse(code)
    for node in ast.walk(m):
        if isinstance(node, ast.FunctionDef) and ast.get_docstring(node):
            node.body = node.body[1:]
    m.body = [
        n
        for n in m.body
        if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
    ]
    name = next(n.name for n in m.body if isinstance(n, ast.FunctionDef))
    final = ast.unparse(m) + "\n"
    manifest.append(
        dict(
            key=key,
            source=source,
            url=url,
            title=title,
            desc=desc,
            code=final,
            name=name,
            aliases=aliases,
            example=example,
            sha256=hashlib.sha256(final.encode()).hexdigest(),
        )
    )


def build():
    snippets, base = archive(
        "30-seconds/30-seconds-of-python",
        "42680a0cd6f7af5282c1a6f943ffd9fc67238e7e",
        "30-seconds-of-python.zip",
        "LICENSE",
        "CC-BY-4.0.txt",
    )
    algo, link = archive(
        "keon/algorithms",
        "5991e05d58daf461ed6a9fc05e47afafc851fd2f",
        "algorithms.zip",
        "LICENSE",
        "Keon-MIT.txt",
    )
    data = json.loads((ROOT / "lessons.json").read_text())
    for group, lessons in data.items():
        for key, spec in lessons.items():
            info = spec.split("|")
            title, example, *aliases = info
            if group == "snippets":
                path = "snippets/" + key + ".md"
                s = snippets(path)
                desc = (
                    s.split("---")[2].strip().split("\n")[0].replace("" + chr(96), "")
                )
                code = re.findall(r"\x60{3}py\n([\s\S]+?)\n\x60{3}", s)[0]
                # Keep a deterministic first occurrence order. Avoid reliance on set iteration.
                if key == "unique-elements":
                    code = code.replace("list(set(li))", "list(dict.fromkeys(li))")
                if key == "median":
                    code = code.replace("list.sort()", "list = sorted(list)")
                if key == "lcm":
                    code = "from math import lcm as _lcm\ndef lcm(numbers):\n    return _lcm(*numbers)"
                if key == "average":
                    code = code.replace("*args", "args")
                if key == "fibonacci":
                    code = (
                        code.replace("return [0]", "return []")
                        .replace("<= n", "< n")
                        .replace("return sequence", "return sequence[:n]")
                    )
                    desc = "Return exactly n Fibonacci numbers starting at zero."
                if key == "factorial":
                    code = code.replace(
                        "not (num >= 0 and num % 1 == 0)",
                        "not isinstance(num, int) or num < 0",
                    ).replace("Exception(", "ValueError(")
                if key == "tail":
                    code = code.replace(" if len(lst) > 1 else lst", "")
                if key == "take-right":
                    code = code.replace(
                        "return itr[-n:]", "return itr[-n:] if n else itr[:0]"
                    )
                if key == "drop-right":
                    code = code.replace("return a[:-n]", "return a[:-n] if n else a[:]")
                if key == "all-equal":
                    code = code.replace("== 1", "<= 1")
                if key == "digitize":
                    code = code.replace("str(n)", "str(abs(n))")
                if key == "hex-to-rgb":
                    code = code.replace(
                        "return tuple", 'hex = hex.lstrip("#")\n  return tuple'
                    )
                record(
                    key,
                    "30 seconds of code",
                    base + path,
                    title,
                    desc,
                    code,
                    aliases,
                    example,
                )
            elif group == "keon":
                path = "algorithms/" + key + ".py"
                code = algo(path)
                if key == "search/binary_search":
                    code = code.split("def binary_search_recur")[0]
                record(
                    key.split("/")[-1].replace("_", "-"),
                    "Keon",
                    link + path,
                    title,
                    aliases[0],
                    code,
                    aliases,
                    example,
                )
            else:
                code = aliases.pop()
                record(key, "SenseLab", "", title, aliases[0], code, aliases, example)
    (ROOT / "programs.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print("programs", len(manifest))


if __name__ == "__main__":
    build()
