import json, random
from data import R


def entries():
    for group in (R / "examples.txt").read_text().strip().split("\n---\n"):
        queries, code = group.split("\n", 1)
        compile(code, "sample", "exec")
        yield queries.split("|"), code + "\n"
    for p in json.loads((R / "programs.json").read_text()):
        yield [p["title"], p["name"].replace("_", " "), p["desc"], *p["aliases"]], p[
            "code"
        ]


def everyday_examples():
    rng = random.Random(21)
    for aliases, code in entries():
        for i in range(24):
            pre = rng.choice(
                [
                    "",
                    "how to",
                    "i need",
                    "create a",
                    "implement",
                    "make a",
                    "write python code for",
                    "show me",
                    "build a",
                    "give me a",
                    "can you write a",
                    "code a",
                    "write a function for",
                    "please",
                    "example of a",
                    "how do i",
                ]
            )
            post = rng.choice(
                [
                    "",
                    " in python",
                    " using python",
                    " example",
                    " function",
                    "",
                    "",
                    " program",
                    " code",
                ]
            )
            yield (" ".join([pre, aliases[i % len(aliases)], post])).strip(), code
