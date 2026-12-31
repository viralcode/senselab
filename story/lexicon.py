"""Word fragments seen at least five times in training, skipping any trailing fragment."""

from collections import Counter
import json
import re
from pathlib import Path
import numpy as np
from prepare import W

vocab = json.load(open(W / "vocab.json"))[0]
vocab[:3] = ["", "", " "]
count = Counter()
for row in np.load(W / "train.npy").tolist():
    s = "".join(map(vocab.__getitem__, row)).lower()
    count.update(re.findall(r"[a-z]+(?=[^a-z])", s))
words = sorted([w for w, n in count.items() if n >= 5])
Path("lexicon.js").write_text(
    "globalThis.storyWords=" + json.dumps(words, separators=(",", ":")) + ";\n"
)
print("Word forms", len(words))
