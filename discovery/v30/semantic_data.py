"""Additional short descriptions of existing operations. No workflow targets."""
from instruction_data import OPS, corpus
import random

variants = [
    "keep only numbers above zero|discard negative values and zeros|exclude zero and negatives|retain strictly positive entries|filter out zero and negative values|reject values that are negative or zero|omit zeros as well as negatives|filter out all negatives and all zeros|only positive values without zero|filter out any number less than or equal to zero",
    "throw out zeros|discard zero entries|strip all zeros|delete every zero|omit values equal to zero|take away all zeros|throw away any zero values|skip zero elements",
    "flip the list|turn the order around|read backwards|invert the sequence|flip items from end to beginning",
    "discard repeated items|remove repeats keeping first appearances|drop duplicates in original order|preserve first occurrences|keep distinct entries in order",
    "arrange smallest to biggest|increasing order of values|rank from least to greatest|sort in ascending numerical order|order low to high",
    "arrange biggest to smallest|decreasing order of values|rank from greatest to least|sort in descending numerical order|order high to low",
    "scale numbers by two|multiply by two|doubling every element|times two|double the entries in the list",
    "raise numbers to power two|multiply every number by itself|each value squared|second power of each number|squaring each number",
    "ignore the signs|remove minus signs|take magnitudes|discard the sign of each value|absolute values of the list|strip negative signs off each value|take away any minus sign|ignore the signs of the numbers|remove the minus from negative entries",
    "truncate to three items|stop after the third element|keep the first three|limit to three entries|slice off everything beyond the third item",
    "remove all values less than zero|keep zero and positive entries|throw out negatives|keep values at least zero|filter out negative numbers|keep positive values including zero|retain both zero and positives|include positive and zero values|discard negatives but include zero|retain only positive numbers and zero|leave zeros and positive values alone",
    "scale numbers by three|multiply by three|tripling all values|times three|three times each value",
    "grand total of the list|add them all together|sum all the entries|compute total|find the sum",
    "number of distinct entries|count different elements|count distinct numbers in list|how many unique values remain|count the unique items",
    "pick the least value|return the lowest entry|smallest remaining value|minimum of the list|find the lowest",
    "pick the greatest value|return the highest entry|largest remaining value|maximum of the list|find the highest",
    "count items divisible by two|how many multiples of two|number divisible by two|count values divisible by two|how many numbers are even",
]


def examples():
    for i, text in enumerate(variants):
        code = "def solve(data):\n    return " + OPS[i][0] + "\n"
        for phrase in text.split("|"):
            yield phrase, code


def contrasts():
    for op in ["sum", "count", "double", "reverse", "square", "sort"]:
        for subset in ["positive", "negative", "odd", "prime"]:
            yield op + " " + subset + " numbers"
    for op in ["sum", "reverse", "sort"]:
        for t in ["the first column", "rows", "two values", "a matrix"]:
            yield op + " " + t


def training_pairs():
    rows = corpus()
    codes = list(dict.fromkeys(c for _, c, _ in rows if c))
    allowed = ["def solve(data):\n    return " + expr + "\n" for expr, _ in OPS[:17]]
    pairs = [
        (q, allowed.index(c) + 1 if c in allowed else 0) for q, c, m in rows if not m
    ]
    pairs.extend((q, allowed.index(c) + 1) for q, c in examples())
    pairs.extend((q, 0) for q in contrasts())
    # Random context words force the encoder to focus on task-bearing content.
    rng = random.Random(301)
    for q, y in pairs[:]:
        if y and not q.startswith(("write ", "please ", "can ", "could ")):
            a = q.split()
            a.insert(
                rng.randrange(len(a) + 1),
                rng.choice(
                    [
                        "the",
                        "each",
                        "every",
                        "all",
                        "remaining",
                        "given",
                        "original",
                        "list",
                        "numbers",
                        "entries",
                        "values",
                        "of",
                        "these",
                    ]
                ),
            )
            pairs.append((" ".join(a), y))
    return pairs, codes, allowed
