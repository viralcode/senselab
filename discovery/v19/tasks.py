"""Independent specifications for the loop challenges. No task names reach the solver."""

from pathlib import Path
import random, json, itertools

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "work/v19"
W.mkdir(exist_ok=True, parents=True)


def run_length(xs, kind):
    best = k = 0
    for j, x in enumerate(xs):
        yes = (
            x > 0
            if kind == "positive"
            else x % 2 == 0 if kind == "even" else j > 0 and x > xs[j - 1]
        )
        k = k + 1 if yes else 0
        best = max(best, k)
    return best


def total_variation(xs):
    return sum(abs(b - a) for a, b in zip([0] + xs, xs))


def rise(xs):
    floor = best = 0
    for x in xs:
        floor = min(floor, x)
        best = max(best, x - floor)
    return best


def trailing(xs):
    out = 0
    for i in reversed(xs):
        if i <= 0:
            break
        out += i
    return out


def balance(xs):
    a = 0
    for v in xs:
        a = abs(v - a)
    return a


def brute(xs):
    return max(
        [0] + [sum(xs[i:j]) for i in range(len(xs)) for j in range(i + 1, len(xs) + 1)]
    )


def discounted(xs):
    return sum(x * 2**i for i, x in enumerate(xs[::-1]))


def maxprefix(xs):
    return max([0] + list(itertools.accumulate(xs)))


def slopes(xs):
    return sum(1 for a, b in zip([0] + xs, xs) if b > a)


def longest(xs):
    return max((len(list(g)) for _, g in itertools.groupby(xs)), default=0)


def maxpair(xs):
    return max([0] + [x * y for x, y in zip(xs, xs[1:])])


def maxdiff(xs):
    return max([0] + [abs(b - a) for a, b in zip([0] + xs, xs)])


tasks = {
    "best contiguous sum with empty allowed": brute,
    "longest positive streak": lambda xs: run_length(xs, "positive"),
    "longest even streak": lambda xs: run_length(xs, "even"),
    "total variation from zero": total_variation,
    "sum of adjacent products": lambda xs: sum(x * y for x, y in zip(xs, xs[1:])),
    "position weighted sum": lambda xs: sum(i * x for i, x in enumerate(xs, 1)),
    "sum of squares": lambda xs: sum(x * x for x in xs),
    "peak prefix sum": maxprefix,
    "maximum distance between neighbors from zero": maxdiff,
    "best adjacent product with zero floor": maxpair,
    "sum of trailing positives": trailing,
    "absolute difference fold": balance,
    "double the running total before adding": discounted,
    "sum of positive squares": lambda xs: sum(x * x for x in xs if x > 0),
    "sum of positive changes from zero": lambda xs: sum(
        max(0, b - a) for a, b in zip([0] + xs, xs)
    ),
    "total of absolute indexed values": lambda xs: sum(
        abs(x) * i for i, x in enumerate(xs, 1)
    ),
    "sum of cubed values": lambda xs: sum(x**3 for x in xs),
    "sum of even squares": lambda xs: sum(x * x for x in xs if x % 2 == 0),
    "sum of squared deviations from previous starting at zero": lambda xs: sum(
        (b - a) ** 2 for a, b in zip([0] + xs, xs)
    ),
    "sum of absolute adjacent products": lambda xs: sum(
        abs(a * b) for a, b in zip(xs, xs[1:])
    ),
}
outside = {
    "count upward changes from zero": slopes,
    "longest equal streak": longest,
    "best rise from earlier low including zero": rise,
    "number of distinct elements": lambda xs: len(set(xs)),
}


def inputs(seed, n, lo, hi, m):
    rng = random.Random(seed)
    return [[rng.randint(-m, m) for i in range(rng.randint(lo, hi))] for _ in range(n)]


probes = inputs(13, 32, 2, 8, 4)
demos = inputs(519, 8, 3, 8, 5)
tests = [[], [0], [1], [-1], [2] * 7, [-2] * 6, [1, -1] * 8, [0, 1, 0, -1]] + inputs(
    726, 120, 1, 16, 9
)
assert not set(map(tuple, demos)) & set(map(tuple, tests))
if __name__ == "__main__":
    data = {
        "probes": probes,
        "exclude": [[fn(x) for x in probes] for fn in tasks.values()],
    }
    (W / "exclude.json").write_text(json.dumps(data))
    (W / "challenge.json").write_text(
        json.dumps(
            [
                dict(
                    name=name,
                    group="core" if name in tasks else "stretch",
                    examples=[[x, f(x)] for x in demos],
                    test=[[x, f(x)] for x in tests],
                )
                for name, f in {**tasks, **outside}.items()
            ]
        )
    )
