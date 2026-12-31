"""Train independent clauses with start/middle/end flags, never entire pipelines."""

import random, sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "v21"))
from chains import STEPS, END

extra = """
[x for x in result if x > @N1@]|keep numbers above #|take values greater than #|filter values over #|only numbers larger than #|keep items more than #|filter greater than #|remove values at most #
[x for x in result if x < @N1@]|keep values below #|take numbers less than #|select items under #|only numbers smaller than #|filter less than #|drop numbers at least #
[x for x in result if x >= @N1@]|keep numbers at least #|remove values below #|drop numbers under #|greater than or equal to #|keep # and above
[x for x in result if x <= @N1@]|keep numbers at most #|remove values above #|drop numbers over #|less than or equal to #|keep # and below
[x for x in result if @N1@ <= x <= @N2@]|keep numbers between # and #|take values from # to #|filter between # and #|select range # to #
[x for x in result if x != @N1@]|exclude #|remove all occurrences of #|drop the number #|skip #|remove #
[x for x in result if x % @N1@ == 0]|keep multiples of #|select values divisible by #|filter numbers that are multiples of #|only numbers divisible by #|all numbers divisible by #|numbers divisible by #|values divisible by #|list numbers divisible by #|return the multiples of #|divisible by #
[x for x in result if x % @N1@ != 0]|drop multiples of #|remove numbers divisible by #|exclude multiples of #|keep values not divisible by #|find numbers not divisible by #|not divisible by #
[x * @N1@ for x in result]|multiply each by #|multiply all values by #|scale them by #|times #|multiply by #|multiply each number by #
[x + @N1@ for x in result]|add # to each|increase every number by #|add #|increment values by #|add # to each element
[x - @N1@ for x in result]|subtract #|decrease each by #|subtract # from every value|decrement by #
[x / @N1@ for x in result]|divide each number by #|divide by #|divide them by #
[x % @N1@ for x in result]|take remainders modulo #|modulo #|mod #|remainder after dividing by #
[x ** 3 for x in result]|cube each value|cube them|cube the numbers|take cubes
[x * 3 for x in result]|triple them|triple all numbers|triple|multiply by three
result[:@N1@]|take first #|keep the first # items|limit to #|return first # values|take # elements
result[-@N1@:] if @N1@ else []|take last #|keep the last # items|return last # values
result[@N1@:]|skip first #|drop the first # items|ignore first #
sorted(result, reverse=True)[:@N1@]|get top #|take the # largest values|return the biggest #|top #
sorted(result)[:@N1@]|get bottom #|take the # smallest values|return the lowest #|bottom #
[x for row in result for x in row]|flatten a nested list|flatten|combine rows|flatten a matrix|flatten a list of lists
[list(row) for row in zip(*result)]|transpose a matrix|transpose|swap rows and columns
[result[i:i + @N1@] for i in range(0, len(result), @N1@)]|chunk into groups of #|split into chunks of size #|group every # elements|make batches of #
[x.strip() for x in result]|strip each string|trim every word|strip whitespace from each item
[x.lower() for x in result]|lowercase each word|lowercase every string|convert each element to lowercase
[x.upper() for x in result]|uppercase each word|capitalize every string fully|convert each element to uppercase
[x for x in result if x]|remove empty strings|drop empty items|remove blanks|filter out empty values
[x for x in result if x is not None]|remove none values|exclude nulls|filter out none
[x for x in result if len(x) > @N1@]|keep words longer than #|strings longer than # characters|filter by length greater than #
[len(x) for x in result]|get length of each word|word lengths|measure each string|convert words to lengths
sorted(result, key=len)|sort by length|order shortest first|sort words by size
" ".join(result)|join with spaces|join words|combine as sentence
",".join(result)|join with commas|comma separated string|join by comma
result.split(",")|split by commas|split on comma|comma separated to list
[int(x) for x in result]|convert each to int|parse integers|convert strings to numbers
[str(x) for x in result]|convert each to string|stringify each number|convert numbers to strings
list(result.keys())|list dictionary keys|get keys|take all keys
list(result.values())|get dictionary values|list all values|take values of dictionary
{v:k for k,v in result.items()}|invert dictionary|swap keys and values|reverse a dictionary
{x:result.count(x) for x in result}|count occurrences|frequency of each item|make a frequency dictionary|count each word
sum(x * x for x in result)|sum of squares|compute the sum of the squares|calculate sum of squared values
[x for x in result if x >= 0]|drop negatives|remove negative numbers|keep nonnegative values
[x for x in result if x % 2 == 0]|remove odd numbers|exclude odds|drop odd values
[x for x in result if x % 2 != 0]|remove even numbers|exclude evens|drop even values
result[0] if result else None|return first item|get first value|head
result[-1] if result else None|return last element|get last item|last value
"""


def clauses():
    for k, (expr, qs) in {**STEPS, **END}.items():
        if k == "none":
            continue
        if k == "dedup":
            expr = "list(dict.fromkeys(result))"
        if k == "max":
            expr = "max(result) if result else None"
        if k == "min":
            expr = "min(result) if result else None"
        yield expr, qs
    for row in extra.strip().splitlines():
        expr, *qs = row.split("|")
        yield expr, qs


def pairs():
    rng = random.Random(2201)
    for expr, qs in clauses():
        for first, last in [(True, True), (False, False), (True, False), (False, True)]:
            code = (
                ("def transform(result):\n" if first else "")
                + "    result = "
                + expr
                + "\n"
                + ("    return result\n" if last else "")
            )
            for i in range(32):
                n = rng.randint(1, 50)
                q = qs[i % len(qs)].replace("#", str(n), 1).replace("#", str(n + 25))
                prefix = rng.choice(
                    [
                        "",
                        "please ",
                        "",
                        "write a function to ",
                        "create a function that will ",
                        "can you ",
                        "",
                        "in python ",
                        "show how to ",
                        "find ",
                        "get ",
                        "return ",
                        "find all ",
                        "give me ",
                    ]
                )
                suffix = rng.choice(
                    [
                        "",
                        "",
                        "",
                        " in a list",
                        " in python",
                        " from the list",
                        " for me",
                    ]
                )
                yield ("beginstep " if first else "morestep ") + (
                    "endstep " if last else "nextstep "
                ) + prefix + q + suffix, code


if __name__ == "__main__":
    from train import fit

    fit("steps", pairs(), 24, 144, 112, 16, 8, 16, threads=3, lr=0.005)
