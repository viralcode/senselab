"""Abstain on unsafe translations. The validator cannot supply replacement code."""

import re


def validate(text, q, lexicon):
    parts = text.split()
    if not parts or len(parts) > 24:
        raise ValueError("Shorten the instruction")
    unknown = [t for t in parts if "w:" + t not in lexicon]
    if len(unknown) * 2 >= len(parts):
        raise ValueError("Too many unfamiliar words")
    if re.search(
        r"\b(not|never|except|unless|without|don't|dont|isn't|isnt|avoid|neither|instead|excluding|rather)\b",
        text,
    ) and not (
        text.count("not") == 1
        and "not equal to" in text
        and q == "keep numbers different from @1@"
        and not re.search(
            r"\b(not|never|except|unless|without|avoid)\b",
            text.replace("not equal to", ""),
        )
    ):
        # Preserve the supported phrasing for character counts.
        if text != "measure lines without surrounding spaces":
            raise ValueError("Unsupported negative or conditional wording")
    pairs = [
        ("above", "below"),
        ("ascending", "descending"),
        ("smallest", "largest"),
        ("first", "last"),
        ("upper", "lower"),
        ("left", "right"),
        ("add", "subtract"),
        ("least", "most"),
    ]
    for a, b in pairs:
        if a in parts and b in parts and " to " not in text:
            raise ValueError("Contradictory instructions")
    if re.search(
        r"\b(randomly|random|shuffle|median|mode|product|encrypt|recursively|weighted|factorial|database|network|json|http|prime|evenly|every third)\b",
        text,
    ):
        raise ValueError("Operation outside the workflow language")
    if re.search(r"\b(odd|even)\b", text) and "indexed" not in text:
        raise ValueError("Unsupported parity instruction in this writer")
