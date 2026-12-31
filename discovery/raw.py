"""Second pipeline. Generate aligned input text and separate entity-only targets."""

from prepare import W, get, hide, random, json
import numpy as np

rng = random.Random(391)
for name, split in [("learn", "train"), ("blind", "val")]:
    d = get(split)
    r = [row for group in d.values() for row in group]
    rng.shuffle(r)
    assert [hide(row) for row in r] == json.load(open(W / (name + ".json")))
    words = [row["tokens"] for row in r]
    labels = np.zeros(sum(map(len, words)), np.uint8)
    offset = 0
    for row in r:
        for k, v in [("h", 1), ("t", 3)]:
            span = row[k][2][0]
            labels[offset + min(span) : offset + max(span) + 1] = v + 1
            labels[offset + min(span)] = v
        offset += len(row["tokens"])
    labels.tofile(W / (name + ".tags"))
    json.dump(words, open(W / (name + ".tokens.json"), "w"))
    print(name, len(words), offset, max(map(len, words)))
