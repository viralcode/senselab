"""Public SQuAD 2.0 input adapter. Only labels from train are used to fit.
https://rajpurkar.github.io/SQuAD-explorer/ (CC BY-SA 4.0).
"""
import collections
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

DIGEST = {
    "train": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "dev": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
}
WORD = r"[0-9A-Za-zÀ-ÖØ-öø-ʯ]+(?:['’.-][0-9A-Za-zÀ-ÖØ-öø-ʯ]+)*|[^\s]"
BOUNDARY = r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9])|\n+"
STOP = "a an the or and are from what whose did how is which this do be has when who does that was have been can to were of as according had he she it at on by in was for whom where why name called these they their there with his her its some but into will would many most much old about what said also not"
IGNORE = set(STOP.split())
CONNECTORS = "in at on by from to as and for of with since between is was are"
WH = "who what when where which why how"
CONFIG = dict(
    word=WORD, boundary=BOUNDARY, skip=STOP, connectors=CONNECTORS, wh=WH, maxWords=64
)


def load(folder, split):
    name = split + "-v2.0.json"
    f = Path(folder) / ("sense30-" + name)
    if not f.is_file():
        with urllib.request.urlopen(
            "https://rajpurkar.github.io/SQuAD-explorer/dataset/" + name, timeout=75
        ) as r:
            raw = r.read()
    else:
        raw = f.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST[split]:
        raise ValueError("Unexpected SQuAD file: " + name)
    if not f.is_file():
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(raw)
    return json.loads(raw)["data"]


def parts(text):
    return [m[0] for m in re.finditer(WORD, text)]


def lower(w):
    return w.lower().replace("’", "'")


def stem(w):
    if len(w) < 4:
        return w
    return re.sub(r"(.{3,}?)(?:ies|ing|ed|es|s)$", r"\1", w)


def terms(q):
    return {stem(t) for t in q if t not in IGNORE and re.search(r"[a-z0-9]", t)}


def segments(text):
    pos = 0
    for match in re.finditer(BOUNDARY, text):
        if match.start() > pos:
            yield pos, text[pos : match.start()]
        pos = match.end()
    if pos < len(text):
        yield pos, text[pos:]


def features(question, tokens):
    # Mirror passage.js. Features describe the relationship of each word
    # to the question, not the document it came from or the answer position.
    q = list(map(lower, parts(question)))
    qset = set(q)
    keywords = terms(q)
    t = list(map(lower, tokens))
    exact = [v in qset for v in t]
    matches = [stem(v) in keywords for v in t]
    coverage = len(keywords & terms(t)) / max(1, len(keywords))
    words = WH.split()
    kind = next((v for v in q if v in words), "")
    shared = [kind == v for v in words] + [
        bool(
            {
                "number",
                "many",
                "much",
                "long",
                "far",
                "percent",
                "amount",
                "size",
                "old",
            }
            & qset
        ),
        bool(
            {"year", "date", "century", "month", "time", "day", "decade", "years"}
            & qset
        ),
        bool({"city", "country", "state", "town", "region", "place", "area"} & qset),
        "name" in qset,
        "by" in qset,
        coverage,
    ]
    x = []
    for i, v in enumerate(t):
        raw = tokens[i]
        prev = t[i - 1] if i else ""
        row = (
            shared
            + [
                exact[i],
                matches[i],
                v in IGNORE,
                raw[0].isupper(),
                raw.isupper() and len(raw) > 1,
                raw[0].isdigit(),
                any(c.isdigit() for c in raw),
                bool(re.fullmatch(r"[12]\d{3}", v)),
                v in [",", ":", ";", "-", "—"],
                v in ["(", ")", '"', "“", "”"],
                not raw[0].isalnum(),
                i == 0,
                i == len(t) - 1,
                min(16, len(v)) / 16,
                sum(matches[max(0, i - 5) : i]) / 5,
                sum(matches[i + 1 : i + 6]) / 5,
                v.endswith("ed"),
                v.endswith("ing"),
                v.endswith("ly"),
            ]
            + [prev == w for w in CONNECTORS.split()]
        )
        assert len(row) == 48
        x.append(row)
    return q, t, x


def questions(articles, seed):
    r = random.Random(seed)
    rows = [(par, qa) for a in articles for par in a["paragraphs"] for qa in par["qas"]]
    r.shuffle(rows)
    return rows


def examples(articles, count, seed):
    # Keep one labeled sentence per sampled question. Include both hard
    # negatives and incidental sentences from the same paragraph.
    rng = random.Random(seed)
    samples = []
    for par, qa in questions(articles, seed):
        ans = qa["answers"]
        question = qa["question"]
        if not ans and rng.random() < 0.66:
            continue
        sentences = list(segments(par["context"]))
        target = ans[0] if ans else (qa.get("plausible_answers") or [{}])[0]
        pos = target.get("answer_start", -1)
        pair = next(((p, s) for p, s in sentences if p <= pos < p + len(s)), None)
        if not pair:
            continue
        if ans and len(sentences) > 1 and rng.random() < 0.16:
            others = [
                (p, s)
                for p, s in sentences
                if p != pair[0] and target["text"].lower() not in s.lower()
            ]
            if others:
                pair = rng.choice(others)
                ans = []
        start, s = pair
        tok = list(re.finditer(WORD, s))
        if not 3 <= len(tok) <= CONFIG["maxWords"]:
            continue
        lo = hi = 0
        if ans:
            first = pos - start
            last = first + len(target["text"])
            inside = [
                i + 1 for i, m in enumerate(tok) if m.start() < last and m.end() > first
            ]
            if not inside or inside[-1] - inside[0] >= 12 or last > len(s):
                continue
            lo, hi = inside[0], inside[-1]
        samples.append((question, [m[0] for m in tok], lo, hi))
        if len(samples) == count:
            break
    return samples


def vocab_for(rows, max_size=1800):
    frequency = collections.Counter()
    for q, t, _, _ in rows:
        frequency.update(map(lower, parts(q) + t))
    return ["<pad>", "<other>", "<null>"] + [
        w for w, n in frequency.most_common(max_size - 3) if n > 3
    ]
