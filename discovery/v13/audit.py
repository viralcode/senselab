"""Second, exploratory evaluation on different subjects plus out-of-memory probes."""

from benchmark import T, fewrel, Language, Memory, key, prompt, W, HERE, json, random


def audit(fresh=False):
    lang = Language(True)
    old, _ = fewrel()
    used = {key(q) for q, *_ in old}
    raw = json.loads((W / "val_wiki.json").read_text())
    rng = random.Random(31452)
    known = []
    missing = []
    seen = set()
    for category, rows in raw.items():
        rng.shuffle(rows)
        template, ask = T[category]
        count = 0
        for r in rows:
            h, a = [" ".join(r["tokens"][i] for i in r[n][2][0]) for n in ["h", "t"]]
            if (
                len(h) < 4
                or len(h) > 50
                or len(a) > 45
                or not key(a)
                or key(a) in key(h)
            ):
                continue
            if any(key(t[0].format(h)) in used for t in T.values()) or key(h) in seen:
                continue
            seen.add(key(h))
            if fresh and count < 20:
                count += 1
                continue
            (known if count < (30 if fresh else 10) else missing).append(
                (template.format(h), ask.format(h), a)
            )
            count += 1
            if count == (40 if fresh else 20):
                break
    mem = Memory(":memory:", lang)
    mem.batch([(q, a, "fewrel", 0.9, False) for q, _, a in known])
    result = {}
    for tag, items in [("stored", known), ("missing", missing)]:
        x = lang.encode([q for _, q, _ in items])
        look = [mem.lookup(v) for v in x]
        result[tag] = {"n": len(items), "accepted": sum(not row[3] for row in look)}
        safe = [
            not r[3] and mem.anchored(q, r[0]["topic"])
            for (_, q, _), r in zip(items, look)
        ]
        result[tag]["accepted_with_guard"] = sum(safe)
        if tag == "stored":
            out = lang.generate(
                [prompt(q, [row[0]]) for (_, q, _), row in zip(items, look)]
            )
            result[tag]["generated_exact"] = sum(
                key(y) == key(t[2]) and not record[3]
                for y, t, record in zip(out, items, look)
            )
            result[tag]["exact_with_guard"] = sum(
                flag and key(y) == key(t[2]) for y, t, flag in zip(out, items, safe)
            )
    print(result)
    (HERE / ("fresh.json" if fresh else "audit.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    audit("--fresh" in sys.argv)
