"""Measurements for generated text, retrieval and continual memory. Run from discovery/."""

import re, random, time, statistics
from language import W, HERE, torch, json, Language
from memory import Memory, key, prompt

# Handwritten evaluation questions only. No template or category list is loaded in production.
T = {
    "P177": ("What does {} cross?", "Which body of water is crossed by {}?"),
    "P364": (
        "What is the original language of {}?",
        "In which language was {} originally made?",
    ),
    "P2094": (
        "What is the weight class of {}?",
        "In which weight division did {} compete?",
    ),
    "P361": ("What is {} part of?", "Which larger whole includes {}?"),
    "P641": ("What sport is associated with {}?", "Which sport does {} relate to?"),
    "P59": ("What constellation contains {}?", "In which constellation is {}?"),
    "P413": ("What playing position does {} have?", "Which position does {} play?"),
    "P206": ("Which body of water is {} near?", "What waterbody is next to {}?"),
    "P412": ("What is the voice type of {}?", "What vocal range is {} known for?"),
    "P155": ("What preceded {}?", "What came immediately before {}?"),
    "P26": ("Who is the spouse of {}?", "Who was married to {}?"),
    "P410": (
        "What is the military rank of {}?",
        "Which rank did {} hold in the military?",
    ),
    "P25": ("Who is the mother of {}?", "What is the name of the mother of {}?"),
    "P463": ("What is {} a member of?", "Which group did {} belong to?"),
    "P40": ("Who is a child of {}?", "Name one of the children of {}."),
    "P921": ("What is the main subject of {}?", "What topic is {} about?"),
}


def fewrel():
    rng = random.Random(2309)
    rows = []
    queries = []
    subjects = set()
    for category, group in json.loads((W / "val_wiki.json").read_text()).items():
        teach, ask = T[category]
        rng.shuffle(group)
        count = 0
        for r in group:

            def span(name):
                return " ".join(r["tokens"][i] for i in r[name][2][0])

            a, b = span("h"), span("t")
            if (
                len(a) < 4
                or len(a) > 50
                or len(b) > 45
                or key(a) in subjects
                or not key(b)
                or key(b) in key(a)
            ):
                continue
            subjects.add(key(a))
            count += 1
            q = teach.format(a)
            rows.append((q, b, "fewrel", 0.9, False))
            queries.append((ask.format(a), q, b))
            if count == 10:
                break
    return rows, queries


def simulated():
    rng = random.Random(325)
    rows = []
    queries = []
    for i in range(96):
        name = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(7))
        q = "What is the access number for " + name + "?"
        gold, bad = rng.sample(range(1000, 9999), 2)
        gold, bad = str(gold), str(bad)
        case = i % 4
        claims = [
            [(gold, 0.9)],
            [(gold, 0.92), (gold, 0.72), (bad, 0.61)],
            [(bad, 0.58), (bad, 0.53), (gold, 0.97)],
            [(bad, 0.86), (bad, 0.84), (gold, 0.76)],
        ][case]
        rng.shuffle(claims)
        for j, (a, t) in enumerate(claims):
            rows.append((q, a, "source " + str(j), t, False))
        queries.append(("Which access number is assigned to " + name + "?", q, gold))
    return rows, queries


def run(lm, rows, queries, synthetic=False):
    mem = Memory(":memory:", lm)
    t = time.perf_counter()
    mem.batch(rows)
    stored = time.perf_counter() - t
    x = lm.encode([q for q, _, _ in queries])
    allprompts = {}
    predictions = []
    timings = {}

    def decode(prompts, label):
        missing = list(dict.fromkeys(p for p in prompts if p not in allprompts))
        before = time.perf_counter()
        if missing:
            allprompts.update(zip(missing, lm.generate(missing, 20)))
        timings[label] = {
            "new_prompts": len(missing),
            "seconds": round(time.perf_counter() - before, 2),
        }
        return [allprompts[p] for p in prompts]

    for v, (q, k, answer) in zip(x, queries):
        order = (mem.matrix @ v).argsort()[::-1]
        evidence = []
        for i in order[:3]:
            evidence.extend(mem.records(mem.keys[i])[::-1])
        ranked, _, sim, reason = mem.lookup(v)
        result = {
            "truth": answer,
            "retrieved": key(k) == ranked["topic"],
            "graph_abstained": bool(reason),
        }
        prompts = {
            "alone": prompt(q),
            "rag3": prompt(q, evidence[:3]),
            "rag1": prompt(q, evidence[:1]),
        }
        for mode in ["vote", "isolated", "shared", "graph"]:
            best, _, _ = mem.resolve(ranked["topic"], mode)
            result[mode + "_selection"] = key(best["answer"]) == key(answer)
            prompts[mode] = prompt(q, [best])
        predictions.append((result, prompts))
    for label in predictions[0][1]:
        answers = decode([p[label] for r, p in predictions], label)
        for (r, _), answer in zip(predictions, answers):
            r[label] = key(answer) == key(r["truth"])
            if label == "graph":
                r["served"] = r["graph"] and not r["graph_abstained"]
        print(label, sum(r[label] for r, p in predictions), timings[label], flush=True)

    def summary(sub):
        return {
            "n": len(sub),
            **{k: sum(int(r[k]) for r, p in sub) for k in sub[0][0] if k != "truth"},
        }

    result = {
        "all": summary(predictions),
        "store_seconds": round(stored, 2),
        "decode": timings,
    }
    if synthetic:
        result["by_case"] = {
            name: summary(predictions[i::4])
            for i, name in enumerate(
                ["single", "majority_right", "reliable_minority", "majority_wrong"]
            )
        }
    return result


def continual(lm):
    import tempfile
    from pathlib import Path

    folder = tempfile.TemporaryDirectory()
    path = Path(folder.name) / "benchmark-memory.sqlite"
    mem = Memory(path, lm)

    def items(i, n):
        return [
            (
                "What is the assigned code for parcel " + str(j) + "?",
                str(6100 + j),
                "registry",
                0.94,
                False,
            )
            for j in range(i, i + n)
        ]

    first = items(0, 48)
    mem.batch(first)

    def test(rows):
        vec = lm.encode([r[0] for r in rows])
        results = [mem.lookup(v) for v in vec]
        return sum(
            not reason and top["answer"] == r[1]
            for (top, _, _, reason), r in zip(results, rows)
        )

    report = {"initial": test(first)}
    mem.batch(items(48, 512))
    report["after_512"] = test(first)
    changed = [(q, str(int(a) + 2000), "admin", 0.99, True) for q, a, *_ in first[:24]]
    mem.batch(changed)
    mem.db.close()
    mem = Memory(path, lm)
    report["revised_reload"] = test(changed)
    report["unchanged_reload"] = test(first[24:])
    mem.db.close()
    folder.cleanup()
    return report


def steps(lm):
    import string

    rng = random.Random(900)

    def nonce():
        return "".join(rng.choice(string.ascii_lowercase) for i in range(6)).title()

    mem = Memory(":memory:", lm)
    triples = [(nonce(), nonce(), nonce()) for i in range(24)]
    rows = []
    for x, y, z in triples:
        rows.extend(
            [
                ("Which station serves " + x + "?", y, "directory", 0.9, False),
                ("Who leads " + y + "?", z, "directory", 0.9, False),
            ]
        )
    mem.batch(rows)
    solved = 0
    for x, y, z in triples:
        path = mem.chain("Which station serves " + x + "?", "Who leads {}?")
        solved += (
            len(path) == 2
            and not path[1]["abstained"]
            and key(path[1]["answer"]) == key(z)
        )
    return {"n": len(triples), "correct": solved}


if __name__ == "__main__":
    import sys

    adapted = "--adapt" in sys.argv
    filename = "with_adapter.json" if adapted else "benchmark.json"
    lm = Language(adapted)
    out = {}
    for name, fn in [
        ("reports", lambda: run(lm, *simulated(), True)),
        ("continual", lambda: continual(lm)),
        ("wikipedia", lambda: run(lm, *fewrel())),
        ("two_step", lambda: steps(lm)),
    ]:
        print(name, flush=True)
        out[name] = fn()
        print(out[name].get("all", out[name]), flush=True)
        (HERE / filename).write_text(json.dumps(out, indent=2) + "\n")
