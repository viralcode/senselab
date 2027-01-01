"""Additional wording probes written after fitting the instruction weights."""
from evaluate import STEPS, ENDS, tasks, evaluate
from instruction_data import corpus

phrases = [
    "filter out anything that is zero or negative",
    "throw away every zero",
    "flip the sequence end to end",
    "discard repeats but preserve first occurrences",
    "put the values in increasing numerical order",
    "arrange the values from biggest down to smallest",
    "scale every entry by two",
    "raise each item to the second power",
    "strip the minus signs from the numbers",
    "truncate the list after its third entry",
    "leave only zero and positive numbers",
    "scale every entry by three",
    "compute the grand total",
    "tell me the number of distinct entries",
    "pick the least of the remaining values",
    "pick the greatest of the remaining values",
    "how many are divisible by two",
    "put the final sequence backwards",
]
assert set(phrases).isdisjoint(q for q, _, _ in corpus())
rewrite = dict(zip([q for q, _ in STEPS + ENDS], phrases, strict=True))
evaluate(
    {" then ".join(rewrite[p] for p in q.split(" then ")): y for q, y in tasks()},
    "challenge.json",
)
