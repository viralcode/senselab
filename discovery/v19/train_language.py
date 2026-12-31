"""Reuse the v18 prompt generator and decoder, with expanded contrasts for v19."""

import sys, json, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v18"))
import train_router as base

original = base.prompts
MATH = {
    "add": [
        "a jar has A N and B more are put in how many are there now",
        "A N were in stock we received B more new total",
        "there are A red N and B blue N what is the total",
        "i earned A dollars and then another B what did i earn in all",
    ],
    "sub": [
        "a bowl had A N B were eaten how many are left",
        "i had A N and B have been eaten how many remain",
        "of A N B were lost how many are left",
        "i had A dollars i paid B how much remains",
        "there were A N and we sold B how many are still there",
        "A N and B were taken away how many are left",
        "i started with A N and donated B how many do i still have",
        "A N B are missing how many remain",
        "a shelf holds A N and i removed B how many now",
        "i have A N i use B how many are unused",
        "the price fell from A to B how much did it fall",
    ],
    "revsub": [
        "what is A less than B",
        "i spent A out of B how much is left",
        "i ate A of my B N how many remain",
        "we removed A from a total of B how many are left",
        "the price rose from A to B how much did it increase",
    ],
    "mul": [
        "in A days i earn B per day total earnings",
        "each of A people gets B N how many N in all",
        "A trays of B N each how many total",
        "A N every day for B days how many altogether",
        "a floor is A feet long and B feet wide what is the area",
        "i pay A dollars for each of B N what is the cost",
        "total distance in A hours at B miles per hour",
    ],
    "div": [
        "A N are shared fairly by B kids how many apiece",
        "A dollars for B N what is price per item",
        "A N at B per box how many boxes",
        "i covered A km in B hours what was my speed",
        "we paid A for B N what did each cost",
        "a total of A N goes into B bags evenly how many per bag",
    ],
    "pct": [
        "how much is A percent of B dollars",
        "what is the tip of A percent on B",
        "what is the discount amount at A percent off B",
        "how much do i save on A at B percent off",
        "A dollars what is the B percent tip alone",
        "what is the tax alone on A dollars at B percent",
    ],
    "discount": [
        "a product priced A dollars is on sale at B percent off what do i pay",
        "how much is a A dollar item after a B percent discount",
        "the original price is A and the discount is B percent what is the sale price",
        "a A dollar jacket is marked down by B percent final price",
        "pay after a A dollar purchase with B percent off",
        "A costs before a discount of B percent net price",
    ],
    "off": [
        "with A percent off a B dollar purchase what is the final price",
        "take a A percent discount from B dollars",
        "an A percent markdown on a B dollar coat what do i pay",
    ],
    "raise": [
        "a A dollar bill plus B percent tip what do i pay",
        "an item costs A add B percent tax what is the total",
        "price A increased by B percent final cost",
        "i paid A plus B percent gratuity how much altogether",
    ],
    "addon": [
        "a A percent tip on a B dollar bill total please",
        "A percent tax is added to B dollars what is the total",
        "after a A percent increase on B dollars how much",
    ],
    "ratio": [
        "i save A dollars on B dollars what percent did i save",
        "i saved A on a B dollar item what percentage did i save",
        "A correct answers out of B what is my percentage",
        "what percent did i save if i saved A from B",
        "a discount of A dollars from a price of B dollars what percent off",
        "A out of B as a percentage",
        "i scored A out of B what percent is that",
    ],
    "perimeter": [
        "a room A metres by B metres what is the perimeter",
        "how much fence to go around a A by B rectangle",
    ],
    "mean": [
        "A and B what is their average",
        "what is halfway between A and B",
        "find the mean value of A and B",
    ],
    "reject": [
        "what do A and B mean",
        "A N and B dollars",
        "the answer is A or B",
        "A cats and B dogs",
        "what is A to the power of B",
        "the numbers are A and B",
        "A N cost B dollars",
        "i am A and you are B",
        "a triangle has sides A and B",
        "a circle with radius A and diameter B",
        "A or B which is bigger",
        "a price was A it is B now percent change",
        "A N and B N",
        "a train at A meets one at B",
        "what is the probability of A or B",
        "a divided by zero A B",
        "A apples and B baskets",
        "the date is A and time B",
    ],
}
CODE = {
    "sort": [
        "sorted copy",
        "sort in ascending order",
        "sort a sequence",
        "return a sorted copy of a list",
        "arrange smallest to largest",
        "order low to high",
        "sort numerically",
        "make a new sorted array",
    ],
    "descending": [
        "sort in descending order",
        "order from high to low",
        "put largest first",
        "arrange greatest to least",
        "sorted descending",
    ],
    "palindrome": [
        "is this a palindrome ignoring punctuation",
        "palindrome ignoring case and spaces",
        "test for palindrome",
        "check if a phrase reads backwards the same",
        "palindrome ignoring punctuation and spaces",
    ],
    "unique-elements": [
        "drop duplicates",
        "remove repeated entries",
        "deduplicate",
        "eliminate duplicates",
        "keep only unique items",
    ],
    "even-list": ["retain even integers", "select evens", "discard odd numbers"],
    "odd-list": ["retain odd integers", "select odds", "discard even numbers"],
    "gcd": ["greatest common divisor of two integers", "largest common divisor"],
    "length": ["count the remaining items", "count how many remain"],
    "sum-list": ["total them", "add them up", "sum the remaining values"],
    "double": ["multiply each by two", "double each entry"],
    "squares": ["square each entry", "square the results"],
    "factorial": ["recursive factorial function", "compute factorial recursively"],
}
MATH["mul"] += [
    "a pack costs A dollars what would B packs cost",
    "i pay A per ticket how much for B tickets",
    "a jar holds A N i fill B jars total N",
    "one basket contains A N if i fill B baskets how many N will i have",
]
MATH["revsub"] += [
    "i gave away A of the B N i had how many remain",
    "A of the B N have gone how many left",
    "after using A out of my B N how many remain",
]
MATH["reject"] += [
    "one ride costs A another ride costs B",
    "a bike costs A and a book costs B",
    "A miles in B hours what color is the car",
    "what is the name of the person with A N and B N",
    "A by B which is bigger",
    "i have A dollars and B N",
]
MATH["pct"] += [
    "how much money do i save with A percent off B",
    "at A percent off B what are my savings",
    "how much is taken off a A dollar price with B percent off",
    "on A what is the discount amount at B percent",
    "how much is the A percent tax on B",
]
MATH["discount"] += [
    "how much will a A dollar coat cost with a B percent markdown",
    "a A dollar item marked down B percent what is the cost",
    "a A price reduced B percent what do i owe",
]
MATH["revRatio"] = [
    "on a purchase of A i saved B what percentage is this",
    "A dollars was the original price B dollars was saved what was the discount rate",
    "of A N B were sold what percent sold",
    "out of A N B were used what percentage were used",
    "i paid A before a saving of B what percent did i save",
    "the total was A and i got B right what percentage",
]
CODE["frequencies"] = [
    "how often each value occurs",
    "make a dictionary of counts for each entry",
    "count each item",
    "frequency of each element",
]


def annotate(s):
    s = s.lower().replace("%", " percent ").replace("percentage", "percent")
    m = re.search(r"\bpercent\b", s)
    if m:
        s += (
            " "
            + ["pctbefore", "pctfirst", "pctsecond"][
                min(2, len(re.findall(r"\d+(?:\.\d+)?", s[: m.start()])))
            ]
        )
    return s


def prompts(mode):
    rng = random.Random(331)
    for k, q in original(mode):
        yield k, annotate(q) if mode == "math" else q
    if mode == "code":
        for key, phrases in CODE.items():
            for phrase in phrases:
                for prefix in [
                    "",
                    "please",
                    "write Python to",
                    "create a function to",
                    "how can I",
                    "given some data",
                    "can you",
                    "I need a routine to",
                    "with an array",
                ]:
                    yield key, prefix + " " + phrase
        return
    for k, phrases in MATH.items():
        for phrase in phrases:
            for i in range(300):
                q = (
                    phrase.replace("A", str(rng.randint(1, 500)))
                    .replace("B", str(rng.randint(1, 90)))
                    .replace(
                        "N",
                        rng.choice(
                            "cookies oranges books mangoes markers pencils sweets tickets apples stickers tokens plates bottles".split()
                        ),
                    )
                )
                yield k, annotate(
                    rng.choice(
                        ["", "please ", "tell me ", "can you calculate ", "solve "]
                    )
                    + q
                    + rng.choice(["", " please", "?", " what is the result"])
                )


if __name__ == "__main__":
    base.prompts = prompts
    model = dict(stop=base.STOP, code=base.train("code"), math=base.train("math"))
    for mode in ["math", "code"]:
        m = model[mode]
        m["embedding"] = [[round(y, 4) for y in x] for x in m["embedding"]]
    (ROOT / "routes.json").write_text(json.dumps(model, separators=(",", ":")))
