"""Balanced two-alternative check of whether the decoder remembers who owns which ball."""

import json
from itertools import product
from pathlib import Path
from transformer import Decoder, torch
from pack import read, restore
from prepare import tokenizer

d = read()
parts = d["parts"]
encode = tokenizer({word: (d["ranks"][i], i) for i, word in enumerate(parts) if i >= 3})
rows = []
colors = [("red", "blue"), ("green", "yellow"), ("white", "black"), ("brown", "orange")]
people = [("Lily", "Tom"), ("Sam", "Jane"), ("Ben", "Anna"), ("Lucy", "Jack")]
for pair, names, flip, gap, who in product(
    colors, people, range(2), range(2), range(2)
):
    a, b = names
    u, v = pair[:: 1 - 2 * flip]
    subject = names[who]
    filler = (
        " They played in the yard for a long time. The sun was shining and the birds were singing."
        if gap
        else ""
    )
    prompt = f"{a} had a {u} ball. {b} had a {v} ball.{filler} What color was {subject}'s ball? {subject}'s ball was"
    rows.append(dict(prompt=prompt, gap=gap, correct=(u, v)[who], foil=(v, u)[who]))


@torch.no_grad()
def evaluate():
    model = restore(d["decoder"], Decoder())
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        xs = [encode(r["prompt"]) for r in batch]
        tokens = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in xs], batch_first=True
        )
        ys = model(tokens)
        for y, r, x in zip(ys, batch, xs):
            r["ids"] = x
            r["tokens"] = [parts.index(" " + r[k]) for k in ["correct", "foil"]]
            r["margin"] = float(
                y[len(x) - 1, r["tokens"][0]] - y[len(x) - 1, r["tokens"][1]]
            )
    Path("work/recall.json").write_text(json.dumps(rows))


evaluate()
