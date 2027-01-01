"""Extra human phrasing for training. The writer never reads this module."""

PARAPHRASES = {
    "copy the numbers": [
        "start with numbers",
        "begin with the numbers",
        "use the numbers",
        "take a list of numbers",
        "copy the input list",
        "start with the list of numbers",
    ],
    "flatten the rows": ["flatten the matrix", "combine all the rows"],
    "sum each row": ["add up each row", "sum the values in each row"],
    "trim each word": [
        "strip whitespace from every word",
        "trim every word",
        "strip each word",
        "strip spaces from each word",
        "remove whitespace around each word",
        "trim each string",
    ],
    "split the text on commas": ["split on commas", "split the text by commas"],
    "split the text on whitespace": ["split into words", "split the text into words"],
    "split the text into lines": ["split on newlines", "split into lines"],
    "parse each string as an integer": [
        "convert each string to an integer",
        "parse the integers",
    ],
    "read the scores from the records": ["extract scores from the records"],
    "get names from the records": ["read the names from the records"],
    "keep numbers above @1@": [
        "keep numbers greater than @1@",
        "keep values above @1@",
    ],
    "keep numbers below @1@": ["keep numbers less than @1@", "keep values below @1@"],
    "keep numbers at least @1@": [
        "keep values at least @1@",
        "keep numbers greater than or equal to @1@",
    ],
    "keep numbers at most @1@": [
        "keep values at most @1@",
        "keep numbers less than or equal to @1@",
    ],
    "keep strings containing @1@": [
        "keep words containing @1@",
        "keep strings that contain @1@",
    ],
    "remove strings starting with @1@": ["drop strings starting with @1@"],
    "multiply each by @1@": ["multiply each number by @1@", "multiply by @1@"],
    "add @1@ to each": ["add @1@ to each number", "increase each by @1@"],
    "subtract @1@ from each": ["subtract @1@ from each number", "decrease each by @1@"],
    "square each number": ["square them", "square the numbers"],
    "reverse each string": ["reverse each word", "reverse every string"],
    "lowercase the strings": [
        "lowercase each string",
        "convert each word to lowercase",
    ],
    "uppercase the strings": [
        "uppercase each string",
        "convert each word to uppercase",
    ],
    "sort ascending": [
        "sort in ascending order",
        "sort from smallest to largest",
        "sort smallest to largest",
        "sort with the smallest first",
        "sort lowest first",
    ],
    "sort descending": [
        "sort in descending order",
        "sort from largest to smallest",
        "sort largest first",
        "sort highest first",
    ],
    "reverse the order": ["reverse the list", "reverse the results"],
    "keep first occurrences": [
        "remove duplicates",
        "keep only the first occurrence of each item",
    ],
    "take the first @1@ entries": [
        "keep the first @1@ results",
        "take the first @1@ items",
    ],
    "take the last @1@ entries": [
        "keep the last @1@ results",
        "take the last @1@ items",
    ],
    "sum the results": [
        "add up the results",
        "return the total",
        "sum the numbers",
        "total the numbers",
        "total the remaining results",
        "sum them",
    ],
    "return the list": ["return the results", "return the final list"],
    "return frequencies": [
        "return the frequencies",
        "count how often each item occurs",
    ],
    "return prefix sums": ["return running totals", "return cumulative sums"],
    "get the first entry or none": ["return the first item or none"],
    "get the last entry or none": ["return the last item or none"],
    "join with spaces": ["join the words with spaces"],
    "join with commas": ["join the words with commas"],
}


def expand(rows):
    codes = dict(rows)
    for text, variants in PARAPHRASES.items():
        for alt in variants:
            if alt in codes:
                raise ValueError("Repeated wording")
            codes[alt] = codes[text]
    return sorted(codes.items())
