"""Question-aware validation and ranking over the reader's original corpus rows."""

import re

WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?", re.I)
COMPARE = re.compile(
    r"\b(?:compar\w*|across|both|contrast\w*|differ\w*|vs|versus)\b", re.I
)
FACT = re.compile(
    r"^\s*(?:who|whose|where|when|which (?:city|town|person|man|king|place)|how (?:many|much|old|long)|what (?:year|number|city|name|person))\b",
    re.I,
)


def tokens(line):
    return [v.lower() for v in WORD.findall(line)]


def focus(req):
    # Older clients omit the resolved attachment, conversation and topic fields.
    # Never guess the subject from a retrieved document.
    terms = req.get("terms")
    if terms is None:
        ignore = set(
            "what do does did how why who where when is are between the a an of on in and from to for about these two books texts say says religions sources tell me please can i compare contrast across both bible quran gita bhagavad dhammapada".split()
        )
        terms = list(
            dict.fromkeys(
                t
                for t in tokens(req["q"].replace("’", "").replace("'", ""))
                if t not in ignore and not COMPARE.fullmatch(t)
            )
        )
    if (
        not isinstance(terms, list)
        or len(terms) > 16
        or any(type(t) != str or not re.fullmatch("[a-z]{2,64}", t) for t in terms)
    ):
        raise ValueError("Invalid topic")
    return terms


def excerpts(lines, terms, proposed):
    if proposed is not None and (
        not isinstance(proposed, list) or len(proposed) != len(lines)
    ):
        raise ValueError("Invalid selections")
    results = []
    for i, line in enumerate(lines):
        w = line.split()
        if proposed is None:
            # Conservative fallback for a caller that supplied only the window IDs.
            offsets = [
                [max(0, j - 6), min(len(w), j + 11)]
                for j, v in enumerate(w)
                if v.lower() in terms
            ][:4]
        else:
            offsets = proposed[i]
        if not isinstance(offsets, list) or len(offsets) > 4:
            raise ValueError("Invalid selections")
        for j, offset in enumerate(offsets):
            if (
                not isinstance(offset, list)
                or len(offset) != 2
                or not all(type(x) == int for x in offset)
            ):
                raise ValueError("Invalid word range")
            a, b = offset
            if not (0 <= a < b <= len(w) and 7 <= b - a <= 24):
                continue
            if a and w[a - 1].lower() in {
                "no",
                "not",
                "never",
                "neither",
                "without",
                "nor",
            }:
                continue
            text = " ".join(w[a:b])
            if all(t in tokens(text) for t in terms):
                results.append((i, j, text))
    return results


def fact(lm, q, lines, terms, ids, tiny=None):
    # Compare all eligible spans. A copied substring alone is insufficient.
    prompts = [
        f"Answer the question using the passage. Copy the answer from the passage. Question: {q} Passage: {s}"
        for s in lines[:6]
    ]
    answers = lm.generate(prompts, limit=36)
    predictions = tiny.read(q, lines[:6]) if tiny else []
    possible = []
    for i, (s, answer) in enumerate(zip(lines, answers)):
        a = answer.strip(' .,"')
        if (
            len(a) < 2
            or a.lower()
            in {"no", "yes", "none", "unknown", "unanswerable", "true", "false"}
            or a.casefold() in q.casefold()
        ):
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(a) + r"(?!\w)", re.I)
        if (
            q.strip().lower().startswith("who ")
            and len({idx for idx, line in zip(ids, lines) if pattern.search(line)}) < 2
        ):
            continue
        for m in pattern.finditer(s):
            context = " ".join(
                s[: m.start()].split()[-12:]
                + m.group().split()
                + s[m.end() :].split()[:12]
            )
            if set(tokens(context)).isdisjoint(terms):
                continue
            possible.append((i, m.group(), context))
            break
    if not possible:
        return {"text": ""}
    vec = lm.encode([q] + [x[2] for x in possible])
    sim = vec[1:] @ vec[0]

    # BERT may corroborate the generated span. Never relax the grounding threshold.
    def agreed(i, word):
        return bool(
            predictions
            and predictions[i]["margin"] > 0
            and predictions[i]["text"].casefold() == word.casefold()
        )

    eligible = [k for k in range(len(possible)) if sim[k] >= 0.24]
    if not eligible:
        return {"text": ""}
    j = max(eligible, key=lambda k: float(sim[k]) + 0.12 * agreed(*possible[k][:2]))
    i, word, _ = possible[j]
    return {"text": word, "position": i, "agreement": agreed(i, word)}


def answer(lm, req, rows, lines, tiny=None):
    q, ids = req["q"], req["ids"]
    terms = focus(req)
    works = req.get("works", [])
    if (
        not isinstance(works, list)
        or len(works) > 66
        or not all(type(w) == str for w in works)
    ):
        raise ValueError("Unknown works")
    groups = [rows[i][0] for i in ids]
    compare = bool(req.get("compare") or COMPARE.search(q) or len(set(works)) > 1)
    if not terms:
        return {"text": ""}
    if not compare and FACT.search(q):
        return fact(lm, q, lines, terms, ids, tiny)
    targets = list(dict.fromkeys(works or groups))
    if compare and (len(targets) < 2 or not set(targets) <= set(groups)):
        return {"text": "", "evidence": []}
    spans = excerpts(lines, terms, req.get("choices"))
    if not spans:
        return {"text": "", "evidence": []}
    # Rescore candidate contexts only. Keep the topic even for nonempty typed prompts.
    vectors = lm.encode(
        [" ".join(terms), q + " " + " ".join(terms)] + [s for _, _, s in spans]
    )
    similarity = vectors[2:] @ (0.60 * vectors[0] + 0.40 * vectors[1])
    best = {}
    for (pos, prior, text), sem in zip(spans, similarity):
        group = groups[pos] if compare else None
        score = float(sem) - 0.085 * prior - (0 if compare else 0.022 * pos)
        if group not in best or score > best[group][0]:
            best[group] = (score, dict(position=pos, text=text))
    if compare and not all(k in best for k in targets):
        return {"text": "", "evidence": []}
    evidence = [best[k][1] for k in (targets if compare else [None])]
    return dict(
        evidence=evidence,
        text="\n".join(f"[{r['position']+1}] {r['text']}" for r in evidence),
    )
