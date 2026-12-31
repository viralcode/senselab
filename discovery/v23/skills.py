"""Small pure Python operations used only to train and evaluate the new writer."""

from corpus import train, writer_pairs


def expressions():
    for line in EXAMPLES.strip().splitlines():
        params, source, *names = line.split("|")
        yield names, params, "return " + source
    for test, noun in [
        ("c.isdigit()", "digits|numbers|numeric characters"),
        ("c.isalpha()", "letters|alphabetic characters|alphabets"),
        ("c.isalnum()", "alphanumeric characters|letters and digits"),
        ("c.isupper()", "uppercase letters|capital letters|upper case characters"),
        ("c.islower()", "lowercase letters|small letters|lower case characters"),
        ("c.isspace()", "whitespace|spaces|white spaces"),
        ('c.lower() in "aeiou"', "vowels|vowel characters"),
        ('c.isalpha() and c.lower() not in "aeiou"', "consonants"),
        (
            "not c.isalnum() and not c.isspace()",
            "special characters|punctuation marks|symbols",
        ),
    ]:
        for op, expr in [
            (
                "count|find the number of|count the number of",
                "sum(1 for c in text if P)",
            ),
            (
                "check whether there are|check if the string contains any",
                "any(P for c in text)",
            ),
            (
                "check if the string contains only|check all characters are",
                "bool(text) and all(P for c in text)",
            ),
            ("extract|keep only|get all", '"".join(c for c in text if P)'),
            ("remove|delete|strip all", '"".join(c for c in text if not (P))'),
            (
                "get indices of|find positions of",
                "[i for i, c in enumerate(text) if P]",
            ),
        ]:
            yield (
                [
                    a + " " + n + " " + b
                    for a in op.split("|")
                    for b in ("in a string", "from a given string", "")
                    for n in noun.split("|")
                ],
                "text",
                "return " + expr.replace("P", test),
            )
    for key, phrase in [
        ("len", "length"),
        ("str.lower", "case insensitive alphabetical order"),
        ("abs", "absolute value"),
        ("lambda x: x[0]", "first element"),
        ("lambda x: x[1]", "second element"),
        ("lambda x: x[-1]", "last element"),
        ("sum", "sum"),
        ("lambda x: x[key]", "given key"),
    ]:
        for rev in [True, False]:
            yield (
                [
                    "sort a list of "
                    + name
                    + " by "
                    + phrase
                    + (" in descending order" if rev else "")
                    for name in (
                        "tuples",
                        "lists",
                        "strings",
                        "dictionaries",
                        "numbers",
                        "elements",
                    )
                ],
                "values, key" if "[key]" in key else "values",
                "return sorted(values, key="
                + key
                + (", reverse=True" if rev else "")
                + ")",
            )
    for op, word in [
        ("+", "add|sum"),
        ("-", "subtract|difference of"),
        ("*", "multiply|product of"),
        ("/", "divide|quotient of"),
    ]:
        for kind in ("lists", "tuples", "vectors"):
            expr = "[a " + op + " b for a, b in zip(x, y)]"
            if kind == "tuples":
                expr = "tuple(" + expr[1:-1] + ")"
            yield (
                [
                    w + " two " + kind + " " + p
                    for w in word.split("|")
                    for p in ["element wise", "element by element", "pairwise", ""]
                ],
                "x, y",
                "return " + expr,
            )
    for data, noun, params in [
        ("values", "list", "values"),
        ("text.split()", "sentence", "text"),
        ("str(abs(n))", "number", "n"),
    ]:
        for expr, verb in [
            ("len(v)", "number of|count"),
            ("len(set(v))", "count distinct|number of unique"),
            ("list(dict.fromkeys(v))", "find unique|remove repeated"),
            (
                "{x: v.count(x) for x in v}",
                "frequency of|count the occurrences of each",
            ),
            ("max(v, key=v.count) if v else None", "most common|most frequent"),
            ("min(v, key=v.count) if v else None", "least frequent|least common"),
            (
                "[x for x in v if v.count(x) == 1]",
                "extract non repeated|find non repeating",
            ),
        ]:
            yield (
                [
                    a + " " + w + " in a " + noun
                    for a in verb.split("|")
                    for w in {
                        "list": ["elements", "items", "values"],
                        "sentence": ["words", "tokens"],
                        "number": ["digits"],
                    }[noun]
                ],
                params,
                "v = " + data + "\nreturn " + expr,
            )


EXAMPLES = """
a, b|a + b|add two numbers|calculate sum of two integers|addition of two values
a, b|a * b|multiply two numbers|product of two integers
a, b|a - b|subtract two numbers|difference between two integers
a, b|abs(a - b)|absolute difference between two numbers
a, b|a / b|divide two numbers|division
a, b|a % b|remainder of two numbers|modulo operation
a, b|a ** b|power of a number|raise to power|exponentiation
a, b|max(a, b)|largest of two numbers|maximum of two integers
a, b|min(a, b)|smallest of two numbers|minimum of two integers
a, b, c|max(a, b, c)|largest of three numbers|maximum of three integers
a, b, c|min(a, b, c)|smallest of three numbers|minimum of three integers
a, b, c|(a + b + c) / 3|average of three numbers
a, b, c|sorted([a,b,c])[1]|middle of three numbers|median of three numbers
n|n * n|square of a number|square an integer
n|n ** 3|cube of a number|cube an integer
n|n ** 0.5|square root of a number
n|n % 2 == 0|check if a number is even|is even
n|n % 2 != 0|check if a number is odd|is odd
n|str(n) == str(n)[::-1]|check if a number is a palindrome|palindromic integer
n|int(str(abs(n))[::-1]) * (-1 if n < 0 else 1)|reverse the digits of an integer|reverse a number
n|sum(int(x) for x in str(abs(n)))|sum the digits of a number|sum of digits of an integer
n|sum(int(x) ** 2 for x in str(abs(n)))|sum of squares of digits of a number
n|int(str(abs(n))[0])|first digit of a number
n|abs(n) % 10|last digit of a number
n|[int(x) for x in str(abs(n))]|split an integer into digits|list of digits of a number
n|n * (n + 1) // 2|sum of first n natural numbers|triangular number
n|n * (n + 1) * (2 * n + 1) // 6|sum of squares of first n natural numbers
n|(n * (n + 1) // 2) ** 2|sum of cubes of first n natural numbers
n|n * n|sum of first n odd numbers
n|n * (n + 1)|sum of first n even numbers
n|[i * i for i in range(1, n + 1)]|list the first n squares|list of squares from one to n
n|[i ** 3 for i in range(1, n + 1)]|list of first n cubes|cubes from one to n
n|bin(n)[2:]|convert decimal integer to binary|binary representation of a number
s|int(s, 2)|convert binary string to decimal number
n|hex(n)[2:]|convert decimal to hexadecimal
n|oct(n)[2:]|convert decimal to octal
n|bin(abs(n)).count("1")|number of set bits in an integer|count ones in binary
year|year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)|test leap year|check whether a year is a leap year
c|c * 9 / 5 + 32|convert celsius to fahrenheit
f|(f - 32) * 5 / 9|convert fahrenheit to celsius
radius|3.141592653589793 * radius ** 2|area of a circle
radius|2 * 3.141592653589793 * radius|circumference of a circle|perimeter of a circle
radius|4 * 3.141592653589793 * radius ** 2|surface area of a sphere
radius|4 / 3 * 3.141592653589793 * radius ** 3|volume of sphere
r, h|3.141592653589793 * r * r * h|volume of a cylinder
r, h|3.141592653589793 * r * r * h / 3|volume of a cone
a, b|a * b|area of a rectangle
a, b|2 * (a + b)|perimeter of a rectangle
a|a * a|area of a square
a|4 * a|perimeter of a square
a|a ** 3|volume of a cube
a|6 * a ** 2|surface area of cube
a, b, c|a * b * c|volume of a cuboid|volume of a rectangular box
a, b, c|a + b + c|perimeter of a triangle
a, b|a * b / 2|area of a triangle
a, b|(a * a + b * b) ** 0.5|hypotenuse of a right triangle|pythagorean theorem
p, r, t|p * r * t / 100|calculate simple interest
p, r, t|p * (1 + r / 100) ** t - p|calculate compound interest
text|text[::-1]|reverse a string
text|text == text[::-1]|test if string is palindrome
a, b|sorted(a) == sorted(b)|check if two strings are anagrams
text|" ".join(text.split()[::-1])|reverse order of words in a string
text|" ".join(w[::-1] for w in text.split())|reverse each word in a sentence
text|" ".join(text.split())|replace multiple spaces with a single space|normalize whitespace
text|text.title()|capitalize the first letter of each word|convert to title case
text|text.swapcase()|swap case of letters in a string|invert case
text|text.strip()|remove leading and trailing spaces
text|text.split()|split a sentence into a list of words
text|list(text)|convert a string into a list of characters
text|len(text)|length of the given string
text|"".join(dict.fromkeys(text))|remove duplicate characters from a string
text|{c: text.count(c) for c in text}|count the frequency of each character in a string
text|next((c for c in text if text.count(c) == 1), None)|first non repeating character in a string
text|max(text.split(), key=len) if text.split() else ""|longest word in a sentence
text|min(text.split(), key=len) if text.split() else ""|shortest word in a sentence
text, sub|text.count(sub)|count occurrences of a substring in a string
text, old, new|text.replace(old, new)|replace all occurrences of a substring
text, ch|text.replace(ch, "")|remove a particular character from a string
text, prefix|text.startswith(prefix)|check if a string starts with a prefix
text, suffix|text.endswith(suffix)|check if string ends with suffix
text, sub|sub in text|check if a string contains a substring
text|text[::2]|characters at even indices in a string
text|text[1::2]|characters at odd indices in a string
text|text[1:-1]|remove first and last character of a string
text|"".join(sorted(text))|sort characters of a string in alphabetical order
values|list(dict.fromkeys(values))|remove duplicates from list preserving order
values|len(values) == len(set(values))|check if all items in a list are unique
values|len(set(values)) <= 1|check if all elements in a list are identical
values|sum(values) / len(values) if values else None|average of a list of numbers
values|max(values) - min(values)|difference between maximum and minimum in a list
values|sorted(set(values))[-2]|second largest number in a list
values|sorted(set(values))[1]|second smallest value in a list
values, k|sorted(values,reverse=True)[:k]|k largest elements from a list
values, k|sorted(values)[:k]|k smallest elements from a list
values|[x for row in values for x in row]|flatten a list of lists
values|[list(row) for row in zip(*values)]|transpose matrix
values|[sum(row) for row in values]|row sums of a matrix
values|[sum(col) for col in zip(*values)]|column sums of a matrix
values|sum(sum(row) for row in values)|sum all elements of a matrix
values|sum(row[i] for i, row in enumerate(values))|sum of main diagonal of matrix|trace of a matrix
values|[values[i:] + values[:i] for i in range(len(values))]|all rotations of a list
values, n|[values[i:i+n] for i in range(0,len(values),n)]|split list into chunks of size n
values, n|values[n:] + values[:n]|rotate a list to the left by n
values, n|values[-n:] + values[:-n]|rotate a list right by n positions
values|values[::2]|list elements at even indices
values|values[1::2]|list elements at odd indices
values|[sum(values[:i+1]) for i in range(len(values))]|cumulative sum of a list|running totals
values|list(zip(values,values[1:]))|consecutive pairs of elements in a list
a, b|list(zip(a,b))|zip two lists into a list of tuples
a, b|dict(zip(a,b))|convert two lists into a dictionary
a, b|a + b|concatenate two lists
a, b|[x for x in a if x in b]|common elements of two lists|intersection of two lists
a, b|[x for x in a if x not in b]|difference between two lists|items in first list not in second
a, b|not set(a).isdisjoint(b)|check if two lists share any common elements
a, b|sum(x*y for x,y in zip(a,b))|dot product of two vectors
a, b|[(x,y) for x in a for y in b]|cartesian product of two lists
a, b|{**a, **b}|merge two dictionaries
data|{v: k for k,v in data.items()}|invert a dictionary|swap keys and values of dictionary
data|list(data.keys())|convert dictionary keys to a list
data|list(data.values())|convert dictionary values to a list
data|sum(data.values())|sum of values in a dictionary
data|max(data, key=data.get)|key with maximum value in dictionary
data|min(data, key=data.get)|key with minimum value in dictionary
data|sorted(data.items(), key=lambda item: item[1])|sort a dictionary by values
data|sorted(data.items())|sort a dictionary by keys
data, k|k in data|check if key exists in a dictionary
"""


def pairs():
    return writer_pairs(expressions, 24, 2302)


if __name__ == "__main__":
    train("skills", pairs, 28, 192, 144)
