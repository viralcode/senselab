"""Prompt segmentation and lossless literal slots shared with the trainer."""

import re

LITERAL = re.compile(r"(?<!\S)(-?\d+|[A-Za-z_.-])(?!\S)")
SEPARATOR = re.compile(r"\s*(?:\bthen\b|;|\n+)\s*", re.IGNORECASE)


def split(prompt):
    items = [p.strip().strip(",").strip() for p in SEPARATOR.split(prompt.strip())]
    if not 2 <= len(items) <= 16 or not all(items):
        raise ValueError("Use 2 to 16 clauses separated by then.")
    return items


def normalize(part):
    if "@" in part:
        raise ValueError("Reserved character in prompt")
    part = " ".join(part.split())
    # A one-letter article is left alone unless it ends a clause or denotes a character.
    places = []

    def place(m):
        value = m[0]
        if (
            value.lower() == "a"
            and m.end() != len(part)
            and not part[m.end() :].lower().startswith(" from ")
        ):
            return value
        if value.lstrip("-").isdigit() and str(int(value)) != value:
            raise ValueError("Use a plain integer without leading zeroes")
        places.append(value)
        return "@1@"

    text = LITERAL.sub(place, part).lower()
    if len(places) > 1 or len(text) > 160:
        raise ValueError("Use one short instruction per step")
    return text, places[0] if places else None


def restore(code, value):
    if code.count("@1@") != int(value is not None) or "@" in code.replace("@1@", ""):
        raise ValueError("Unexpected literal slot")
    if value is not None and not re.fullmatch(r"-?\d+", value) and '"@1@"' not in code:
        raise ValueError("A number was expected in this step")
    return code.replace("@1@", value or "")
