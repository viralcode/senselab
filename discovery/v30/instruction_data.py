"""Small supervised instruction corpus. No benchmark files are read here."""
import random

# Reusable targets for the frozen v29 token decoder.
OPS = [
    (
        "[x for x in data if x > 0]",
        "keep positive numbers|retain only positive integers|keep values greater than zero|filter for positive numbers|drop nonpositive values",
    ),
    (
        "[x for x in data if x != 0]",
        "remove zeros from list|drop zeros|exclude zeros|keep nonzero entries|remove all zero values",
    ),
    (
        "data[::-1]",
        "reverse the list|reverse a list|reverse the order|return the list backwards|put entries in reverse order",
    ),
    (
        "list(dict.fromkeys(data))",
        "remove duplicate values|keep one copy per item|remove duplicates preserving order|unique values in original order|deduplicate the list",
    ),
    (
        "sorted(data)",
        "sort numbers ascending|arrange from lowest to highest|sort smallest first|order from low to high|sort increasing",
    ),
    (
        "sorted(data, reverse=True)",
        "sort numbers in descending order|arrange from highest to lowest|order largest first|sort decreasing|sort highest first",
    ),
    (
        "[2 * x for x in data]",
        "double each number|multiply all items by two|double every value|multiply each number by 2|twice every entry",
    ),
    (
        "[x * x for x in data]",
        "square each number|square every value|square all entries|return the squares|square them",
    ),
    (
        "[abs(x) for x in data]",
        "take absolute values|calculate the magnitude of every number|get absolute values|absolute value of each integer|make all values nonnegative",
    ),
    (
        "data[:3]",
        "keep the first three elements|take the first 3 values|first three entries|keep only three items from the beginning|slice first 3",
    ),
    (
        "[x for x in data if x >= 0]",
        "remove negative numbers|discard negative entries|drop values below zero|keep nonnegative integers|exclude negatives",
    ),
    (
        "[x * 3 for x in data]",
        "multiply each value by 3|triple each number|multiply all items by three|triple every item|multiply each integer by 3",
    ),
    (
        "sum(data)",
        "sum the list|add up the numbers|total all items|sum all values|return their sum",
    ),
    (
        "len(set(data))",
        "count distinct elements|how many unique items|number of different numbers|count unique values|how many distinct values are there",
    ),
    (
        "min(data) if data else None",
        "find the minimum|return the smallest number|lowest value|smallest element|get the minimum number",
    ),
    (
        "max(data) if data else None",
        "get the largest number|find the maximum|highest value|largest element|return the maximum value",
    ),
    (
        "sum(1 for x in data if x % 2 == 0)",
        "count even numbers|how many even numbers|count the even integers|number of even values|count even entries",
    ),
    (
        "[x for x in data if x % 2 == 0]",
        "keep even integers|filter for even numbers|keep only even values|exclude the odd numbers",
    ),
    (
        "[x for x in data if x % 2 != 0]",
        "keep odd integers|filter for odd numbers|keep only odd values|exclude the even numbers",
    ),
    (
        "data.upper()",
        "convert a string to uppercase|uppercase text|capitalize all letters|make the text uppercase",
    ),
    (
        "data.lower()",
        "convert a string to lowercase|lowercase text|make all letters lowercase|make the text lowercase",
    ),
    (
        "data[::-1]",
        "reverse a string|reverse the text|reverse the characters|write the string backwards",
    ),
]
# Python targets are used only during fitting. @ is a pointer to source text.
def corpus():
    rng = random.Random(3041)
    rows = []

    def add(q, code=None, copy=None):
        rows.append((q, code, copy))

    prefixes = [
        "",
        "please ",
        "write a program to ",
        "write a python script to ",
        "create code to ",
        "can you ",
        "could you please ",
        "make a program that ",
        "generate a function to ",
        "in python ",
    ]
    for expr, variants in OPS:
        code = "def solve(data):\n    return " + expr + "\n"
        for q in variants.split("|"):
            if any(t.isdigit() for t in q.split()):
                continue
            add(q, code)
            add(rng.choice(prefixes[1:]) + q, code)
    messages = [
        "Welcome",
        "good morning",
        "bright red sky",
        "ready now",
        "All systems go!",
        "Solar winds",
        "Bonjour",
        "Nice to meet you",
        "Goodbye",
        "take care",
        "Testing",
        "See you soon",
        "Happy birthday!",
        "Green light",
        "Blue ocean",
        "Have a nice day",
        "Success",
        "Thank you",
        "Morning, friend!",
        "Time to travel",
    ]
    verbs = [
        "print",
        "print",
        "display",
        "output",
        "show",
        "say",
        "prints",
        "displays",
        "outputs",
        "print the message",
        "print the text",
        "write out",
        "echo",
    ]
    for i in range(200):
        msg = rng.choice(messages)
        if i % 3 == 0:
            msg = rng.choice(
                [
                    '"even numbers"',
                    "'my input'",
                    '"3 + 5"',
                    "'red'",
                    "“Sunday”",
                    '"x"',
                    '"print this"',
                    '"good night"',
                ]
            )
        q = (
            rng.choice(prefixes)
            + rng.choice(verbs)
            + " "
            + msg
            + rng.choice(["", "", "", "", " in Python", " on the screen"])
        )
        add(q, "print(@)\n", msg)
    for t in ['"a"', "'hi there'", '"123"', "'then go'", '"a b c"', '""']:
        add("print(" + t + ")", "print(@)\n", t)
        add("display " + t, "print(@)\n", t)
    for target, phrases in [
        (
            "range(n)",
            [
                "numbers from 0 to n minus one",
                "each number from 0 to n-1",
                "the first n integers starting at zero",
                "integers from zero up to but excluding n",
            ],
        ),
        (
            "range(1, n + 1)",
            [
                "numbers from 1 to n",
                "one through n",
                "the numbers 1 through n",
                "all integers from one to n",
            ],
        ),
        (
            "range(2, n + 1, 2)",
            [
                "even numbers up to n",
                "positive even numbers through n",
                "even numbers from 1 to n",
                "even integers between 1 and n",
            ],
        ),
        (
            "range(1, n + 1, 2)",
            [
                "odd numbers up to n",
                "positive odd numbers through n",
                "odd numbers from 1 to n",
                "odd integers between 1 and n",
            ],
        ),
    ]:
        for text in phrases:
            for prefix in [
                "print ",
                "display ",
                "write a program to print ",
                "please output ",
            ]:
                add(
                    prefix + text,
                    "def solve(n):\n    for i in " + target + ":\n        print(i)\n",
                )
    for phrase in [
        "print numbers",
        "print even numbers",
        "print odd numbers",
        "print a list",
        "print i",
        "print x",
        "print the sum of two numbers",
        "print the result",
        "print variable",
        "print n",
        "print numbers from 1 to 10",
        "print a multiplication table",
        "print each item",
        "print the input",
        "print the current date",
        "print text twice",
        "print a triangle pattern",
        "print something 5 times",
        "print fibonacci series",
        "print all prime numbers",
        "print the result of adding two inputs",
        "print multiples of five",
        "print the value of x",
        "print each line",
        "print names in a loop",
        "print the second element",
        "print a countdown",
        "print negative integers",
        "print the string backwards",
        "print squares of the list",
        "return a string",
        "check if a number is even",
        "create a while loop",
        "search a 2d array",
        "calculate the score for a list of numbers",
        "get the last column",
        "sum each row",
        "sum the values in each row",
        "sort by length",
        "sort odd numbers",
        "sum the digits of a number",
        "sum of two integers",
        "add two numbers",
        "multiply two numbers",
        "count words",
        "find the longest word",
        "first character of a string",
        "write a web server",
        "read a csv file",
        "calculate area",
        "sum odd numbers",
        "return the mean",
        "reverse words in a sentence",
        "sort the rows of a matrix",
        "write a for loop",
        "read a file",
        "build an api",
        "convert miles to kilometers",
        "minimum of two numbers",
        "first three letters",
        "split string on commas",
        "list files",
        "count vowels",
        "find the largest prime number",
        "sum numbers at even indices",
        "print then reverse a list",
        "print 2 + 2",
        "print(variable)",
        "display user input",
        "display numbers in reverse",
        "output the sum",
        "show the list",
        "show all numbers",
        "print the first n prime numbers",
        "print a string in uppercase",
    ]:
        add(phrase)
        add(rng.choice(prefixes[1:]) + phrase)
    # Contrast numeric operands with similar prompts and unsupported constraints.
    for n in [2, 3, 6, 8, 12]:
        for prefix in ["", "please "]:
            for phrase in [
                "keep the first {} items",
                "take the first {} values",
                "first {} entries",
                "slice first {}",
                "keep the first {} elements",
            ]:
                add(
                    prefix + phrase.format(n), "def solve(data):\n    return data[:#]\n"
                )
            for phrase in [
                "multiply each value by {}",
                "multiply all items by {}",
                "multiply every number by {}",
                "multiply each integer by {}",
            ]:
                add(
                    prefix + phrase.format(n),
                    "def solve(data):\n    return [x *# for x in data]\n",
                )
    for n in ["two", "four", "five", "six", "seven", "ten"]:
        for phrase in [
            "keep the first {} elements",
            "take the first {} values",
            "return the first {} items",
        ]:
            add(phrase.format(n))
        if n != "two":
            add("multiply each number by " + n)
    for suffix in [" twice", " three times", " 6 times", " 2 times", " in a loop"]:
        for msg in ["Fresh breeze", "Flame", "Pale orange sun", '"Good day"']:
            add("print " + msg + suffix)
            add("write a program to display " + msg + suffix)
    return list(dict.fromkeys(rows))
