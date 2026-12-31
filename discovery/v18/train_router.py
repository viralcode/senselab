"""Learn prompt to lesson and prompt to arithmetic plan, including digit masking."""

import re, random, json, torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from collections import Counter
from train_code import ROOT, tensor

STOP = "a an the in on at me python program programming write code function algorithm for returns return with to how can could do i please implements implement create using make method example give show some want need this that it simple use using from my which of list array numbers number elements values items then them calculate find get".split()


def features(text, mode):
    words = re.findall(
        "[a-z]+|#|%", re.sub(r"\d+(?:\.\d+)?", "#", text.lower().replace("_", " "))
    )
    if mode == "code":
        words = [w for w in words if w not in STOP and w != "#"]
    grams = ["~" + w[:5] for w in words if len(w) > 5]
    return words + [a + " " + b for a, b in zip(words, words[1:])] + grams


def prompts(mode):
    rng = random.Random(187)
    if mode == "code":
        docs = json.loads((ROOT / "programs.json").read_text())
        for row in docs:
            phrases = [
                row["title"],
                *row["aliases"],
                row["name"].replace("_", " "),
                row["desc"],
                row["title"],
            ]
            extra = {
                "even-list": [
                    "extract even numbers",
                    "select the even integers",
                    "keep even values only",
                ],
                "odd-list": [
                    "extract odd numbers",
                    "odd integers",
                    "select odd values",
                ],
                "squares": ["square each one", "square all values"],
                "positive": ["extract positive numbers"],
                "negative": ["extract negative numbers"],
                "unique-elements": ["strip duplicate values"],
                "sum-list": ["compute their sum", "calculate the sum"],
                "descending": ["put in descending order"],
                "sort": ["sort these values in ascending order"],
            }
            phrases += extra.get(row["key"], [])
            for phrase in phrases:
                for intro in [
                    "",
                    "write code to",
                    "give me an algorithm for",
                    "how do I",
                    "in python",
                    "can you implement",
                    "a simple function that",
                    "I need to",
                    "please create a method for",
                ]:
                    yield row["key"], intro + " " + phrase + rng.choice(
                        [
                            "",
                            " using python",
                            " in a list",
                            " for numbers",
                            " for my array",
                            "",
                        ]
                    )
    else:
        for label, forms in json.loads((ROOT / "stories.json").read_text()).items():
            for s in forms:
                for _ in range(350):
                    a, b = rng.randint(1, 9900), rng.randint(1, 99)
                    q = s.replace("A", str(a)).replace("B", str(b))
                    for noun in [
                        "apples",
                        "oranges",
                        "tokens",
                        "books",
                        "pens",
                        "pencils",
                        "cards",
                        "sweets",
                        "balls",
                        "cookies",
                    ]:
                        q = q.replace(
                            noun,
                            rng.choice(
                                [
                                    "coins",
                                    "bananas",
                                    "marbles",
                                    "cakes",
                                    "stickers",
                                    "bottles",
                                    "lemons",
                                    "balls",
                                    "toys",
                                    noun,
                                ]
                            ),
                        )
                    if rng.random() < 0.5:
                        k = rng.choice(
                            [
                                "carton",
                                "group",
                                "container",
                                "tray",
                                "shelf",
                                "case",
                                "basket",
                                "bin",
                                "bag",
                            ]
                        )
                        q = re.sub(
                            r"\b(?:boxes|packs|trays|cases|bags|crates|packets|containers)\b",
                            k + "s",
                            q,
                        )
                        q = re.sub(
                            r"\b(?:box|pack|tray|case|bag|crate|packet|container)\b",
                            k,
                            q,
                        )
                    yield label, rng.choice(
                        ["", "please ", "solve ", "calculate ", "help me with "]
                    ) + q + rng.choice(
                        ["", "?", " please", " what is the answer", " how much"]
                    )


def train(mode):
    torch.manual_seed(187)
    torch.set_num_threads(3)
    examples = list(prompts(mode))
    labels = list(dict.fromkeys(k for k, _ in examples))
    strings = [features(q, mode) for _, q in examples]
    vocab = sorted({f for s in strings for f in s})
    ix = {k: i for i, k in enumerate(vocab)}
    width = max(map(len, strings))
    x = torch.zeros(len(strings), width, dtype=torch.long)
    for i, s in enumerate(strings):
        x[i, : len(s)] = torch.tensor([ix[w] + 1 for w in s])
    y = torch.tensor([labels.index(k) for k, _ in examples])
    emb = nn.Embedding(len(vocab) + 1, 96, padding_idx=0)
    nn.init.normal_(emb.weight, std=0.12)
    with torch.no_grad():
        emb.weight[0].zero_()
    proj = nn.Linear(96, 64)
    if mode == "code":
        ctx = torch.tensor(json.loads((ROOT / "decoder.json").read_text())["context"])
    else:
        ctx = torch.randn(len(labels), 64)
    keys = F.normalize(ctx, dim=-1)
    opt = torch.optim.AdamW([*emb.parameters(), *proj.parameters()], lr=0.009)

    def logits(u):
        return F.normalize(proj(torch.tanh(emb(u).sum(1))), dim=-1) @ keys.T * 17

    epochs = 24 if mode == "code" else 8
    for e in range(epochs):
        for b in torch.randperm(len(x)).split(256):
            z = x[b]
            if mode == "code" and e < epochs - 3:
                z = z.masked_fill(torch.rand(z.shape) < 0.08, 0)
            loss = F.cross_entropy(logits(z), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        hits = int(
            sum(
                int((logits(x[b]).argmax(1) == y[b]).sum())
                for b in torch.arange(len(x)).split(512)
            )
        )
    report = dict(
        prompts=len(y),
        training_hits=hits,
        epochs=epochs,
        classes=len(labels),
        feature_sets=len(set(tuple(t) for t in strings)),
    )
    print(mode, report, flush=True)
    return dict(
        metrics=report,
        labels=labels,
        vocab=vocab,
        embedding=tensor(emb.weight[1:]),
        weight=tensor(proj.weight),
        bias=tensor(proj.bias),
        keys=tensor(keys),
    )


if __name__ == "__main__":
    (ROOT / "routes.json").write_text(
        json.dumps(
            dict(stop=STOP, code=train("code"), math=train("math")),
            separators=(",", ":"),
        )
    )
