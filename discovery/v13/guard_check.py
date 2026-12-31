"""Does the late token guard change the original 256 in-memory benchmark queries?"""

from benchmark import fewrel, simulated, Memory, Language, HERE, json

if __name__ == "__main__":
    model = Language()
    result = {}
    for fn in [fewrel, simulated]:
        rows, queries = fn()
        m = Memory(":memory:", model)
        m.batch(rows)
        x = model.encode([q for q, k, a in queries])
        lookup = [m.lookup(v) for v in x]
        result[fn.__name__] = {
            "n": len(queries),
            "accepted": sum(
                not r[3] and m.anchored(q, r[0]["topic"])
                for (q, _, _), r in zip(queries, lookup)
            ),
        }
    print(result)
    (HERE / "guard.json").write_text(json.dumps(result, indent=2) + "\n")
