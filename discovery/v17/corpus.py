"""Rebuild the additional English windows from pinned Project Gutenberg editions."""

import hashlib, json, gzip, re, unicodedata
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parents[1] / "readings"
WORK = ROOT.parent / "work/v17/books"
EXTRA = ROOT / "extra.json.gz"
BOOKS = json.loads((ROOT / "books.json").read_text())
ORIGINAL = 72296


def original():
    raw = gzip.decompress((CORPUS / "passages.json.gz").read_bytes())
    assert (
        hashlib.sha256(raw).hexdigest()
        == "f0441e39e2bc8e523b4bacf05cf4000f6716743ad2a9cf780ebcfe913bd7254a"
    )
    return json.loads(raw)


def rows():
    return original() + json.loads(gzip.decompress(EXTRA.read_bytes()))


def sources():
    return json.loads((CORPUS / "sources.json").read_text()) + [
        [b["key"], b["title"], b["url"], b["sha256"], [[b["first"], b["last"]]]]
        for b in BOOKS
    ]


def pack(data):
    return gzip.compress(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(),
        compresslevel=5,
        mtime=0,
    )


def signature(row):
    s = unicodedata.normalize("NFKD", row[4] + " " + row[5]).lower()
    return hashlib.sha256(re.sub("[^a-z]+", "", s).encode()).digest()


def windows(b):
    path = WORK / (b["id"] + ".txt")
    if not path.exists():
        raw = urlopen(b["url"], timeout=90).read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != b["sha256"]:
        raise ValueError("Edition changed: " + b["url"])
    if not path.exists():
        path.write_bytes(raw)
    words = []
    for i, line in enumerate(
        raw.decode("utf8").splitlines()[b["first"] - 1 : b["last"]], b["first"]
    ):
        if re.search(
            r"https?://|gutenberg|transcriber.s note|\[illustration|\.{4,}", line, re.I
        ):
            continue
        for word in re.findall(r"[^\W\d_]+(?:[’'][^\W\d_]+)*", line):
            if not words:
                start = i
            words.append(word)
            if len(words) == 64:
                yield [
                    b["key"],
                    b["id"],
                    start,
                    i,
                    " ".join(words[:32]),
                    " ".join(words[32:]),
                ]
                words = []


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    seen = {signature(row) for row in original()}
    additions = []
    skipped = 0
    for b in BOOKS:
        for row in windows(b):
            key = signature(row)
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            additions.append(row)
    EXTRA.write_bytes(pack(additions))
    print(
        "new, skipped, total, bytes:",
        len(additions),
        skipped,
        ORIGINAL + len(additions),
        EXTRA.stat().st_size,
    )
