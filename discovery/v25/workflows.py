"""Deterministic test inputs and reference outputs for workflow tasks."""

from corpus import BANKS, program, render


def pipelines(uid):
    # The reference comes exclusively from fixed fragments in corpus.py.
    # Neural drafts are never executed here. They go to the restricted judge.
    parts = program(uid)
    q, reference = render(parts)
    family = uid % 2
    k = BANKS[family][0].index(parts[0])
    nums = [-80, -5, 0, 1, 3, 7, 100, 234, 8, -5, 0, 1]
    words = [
        " a.b ",
        "stone",
        "0",
        "_tt",
        "a",
        "0",
        "same",
        "2",
        "room 1",
        "abcdef0123456789",
    ]
    groups = [[a] for a in nums] + [[], nums]
    scores = [{"score": x} for x in nums]
    if family == 0:
        x = [
            nums,
            groups,
            words,
            groups,
            words,
            nums,
            scores,
            groups,
            groups,
            list(map(str, nums)),
        ][k]
    else:
        x = [
            words,
            " ".join(words),
            [words, words[::-1]],
            ",".join(words),
            [{"name": s} for s in words],
            words,
            "\n".join(words),
            nums,
        ][k]
    scope = {}
    exec(compile(reference, "trusted generator", "exec"), scope)  # noqa: S102
    checks = []
    for a in [x[:0], x[:1], x, x[::-1], x[2:], x + x]:
        expected = scope["transform"](a)
        checks.append(f"assert transform({a!r}) == {expected!r}")
    return q, checks, reference
