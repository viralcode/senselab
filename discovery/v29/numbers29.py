"""Original numeric exercises for training. No code from this file runs in inference.

Use nonempty sequences when an extremum or mean requires one, nonnegative counts,
positive geometric lengths, and valid real arguments to each mathematical function.
Conversions use international units, US gallons and avoirdupois pounds.
"""


def _source(args, body):
    return f"def solve({args}):\n    " + body.strip().replace("\n", "\n    ") + "\n"


def _names(args, body, names):
    code = _source(args, body)
    for name in names.split("|"):
        yield name, code


def _formulas(args, expression, names):
    prelude = "import math\n" if "math." in expression else ""
    code = _source(args, prelude + "return " + expression)
    for i, name in enumerate(names.split("|")):
        for prefix in (
            ("find the ", "calculate the ", "compute ")
            if i == 0
            else ("get the ", "return the ")
        ):
            yield prefix + name, code


def _basic():
    for args, expr, names in [
        (
            "a, b",
            "a + b",
            "sum of two numbers|total of two integers|addition of two values",
        ),
        (
            "a, b",
            "a - b",
            "difference between two numbers|first integer minus the second",
        ),
        ("a, b", "a * b", "product of two numbers|multiplication of two integers"),
        ("a, b", "a / b", "quotient of two numbers|ratio of two values"),
        (
            "a, b",
            "a // b",
            "integer quotient of two numbers|floor division of two integers",
        ),
        ("a, b", "a % b", "remainder of two numbers|remainder after dividing a by b"),
        (
            "a, b",
            "divmod(a, b)",
            "quotient and remainder of two integers|integer quotient and remainder",
        ),
        (
            "a, b",
            "abs(a - b)",
            "absolute difference between two numbers|distance between two points on the number line",
        ),
        ("a, b", "(a + b) / 2", "average of two numbers|arithmetic mean of two values"),
        ("a, b, c", "(a + b + c) / 3", "average of three numbers|mean of three values"),
        ("a, b", "max(a, b)", "maximum of two numbers|larger of two integers"),
        ("a, b", "min(a, b)", "minimum of two numbers|smaller of two integers"),
        (
            "a, b, c",
            "max(a, b, c)",
            "largest of three numbers|maximum of three numbers|greatest among three integers",
        ),
        (
            "a, b, c",
            "min(a, b, c)",
            "smallest of three numbers|minimum of three numbers|least among three integers",
        ),
        (
            "a, b, c",
            "sorted([a, b, c])[1]",
            "middle of three numbers|median of three numbers",
        ),
        ("n", "abs(n)", "absolute value of a number|magnitude of an integer"),
        ("n", "(n > 0) - (n < 0)", "sign of a number|sign of the given integer"),
        ("n", "n ** 2", "square of a number|square of an integer"),
        ("n", "n ** 3", "cube of a number|third power of an integer"),
        (
            "n",
            "math.sqrt(n)",
            "square root of a number|positive square root of an integer",
        ),
        ("n", "math.cbrt(n)", "cube root of a number|real cube root of an integer"),
        ("n", "math.floor(n)", "floor of a number|integer rounded down"),
        ("n", "math.ceil(n)", "ceiling of a number|integer rounded up"),
        ("n", "round(n)", "nearest integer to a number|rounded number"),
        (
            "n, k",
            "round(n, k)",
            "number rounded to k decimal places|result of rounding a float to k places",
        ),
        (
            "n",
            "1 / n",
            "reciprocal of a number|multiplicative inverse of a real number",
        ),
        ("n", "n / 2", "half of a number|half of the given value"),
        (
            "a, b",
            "math.sqrt(a * b)",
            "geometric mean of two numbers|square root of the product of two values",
        ),
        (
            "a, b",
            "2 * a * b / (a + b)",
            "harmonic mean of two numbers|harmonic average of two values",
        ),
        (
            "a, b",
            "a * 100 / b",
            "percentage of a relative to b|first number as a percentage of the second",
        ),
        (
            "a, b",
            "(b - a) * 100 / a",
            "percentage change from a to b|percent increase from the old value to the new one",
        ),
        (
            "p, r, t",
            "p * r * t / 100",
            "simple interest|simple interest on a principal over t years",
        ),
        (
            "p, r, t",
            "p * ((1 + r / 100) ** t - 1)",
            "compound interest|annual compound interest after t years",
        ),
        (
            "n",
            "n * (n + 1) // 2",
            "sum of first n natural numbers|sum of integers from 1 to n|nth triangular number",
        ),
        (
            "n",
            "n * (n + 1) * (2 * n + 1) // 6",
            "sum of squares of first n natural numbers|sum of squares from 1 to n",
        ),
        (
            "n",
            "(n * (n + 1) // 2) ** 2",
            "sum of cubes of first n natural numbers|sum of cubes from 1 to n",
        ),
        (
            "n",
            "sum(1 / i for i in range(1, n + 1))",
            "nth harmonic number|sum of reciprocals of the first n integers",
        ),
        (
            "a, d, n",
            "a + (n - 1) * d",
            "nth term of an arithmetic progression|nth number of an arithmetic sequence",
        ),
        (
            "a, r, n",
            "a * r ** (n - 1)",
            "nth term of a geometric progression|nth number of a geometric sequence",
        ),
        ("n", "math.log(n)", "natural logarithm of a number|logarithm to base e"),
        ("n", "math.log10(n)", "common logarithm of a number|base ten logarithm"),
        ("n", "math.sin(n)", "sine of an angle in radians|sine of a number"),
        ("n", "math.cos(n)", "cosine of an angle in radians|cosine of a number"),
        ("n", "math.tan(n)", "tangent of an angle in radians|tangent of a number"),
        (
            "n",
            "math.exp(n)",
            "exponential of a number|value of e raised to the given number",
        ),
        (
            "a, b, c",
            "b * b - 4 * a * c",
            "discriminant of a quadratic equation|quadratic discriminant",
        ),
        (
            "a, b, c",
            "(-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)",
            "positive branch of the quadratic formula|quadratic root using the plus sign",
        ),
    ]:
        yield from _formulas(args, expr, names)

    for args, body, names in [
        (
            "a, b",
            "return a + b",
            "add two numbers|add two integers|add a and b|sum two numbers",
        ),
        (
            "a, b",
            "return a - b",
            "subtract two numbers|subtract b from a|subtract two integers|take the second number away from the first",
        ),
        (
            "a, b",
            "return a * b",
            "multiply two numbers|multiply a by b|multiply two integers|multiply two floats",
        ),
        (
            "a, b",
            "return a / b",
            "divide two numbers|divide a by b|divide the first integer by the second|divide two floats",
        ),
        (
            "a, b",
            "return b, a",
            "swap two numbers|interchange two variables|exchange the values of a and b|swap the two values",
        ),
        (
            "n",
            "return n ** 2",
            "square a number|square an integer|square the input|raise the number to the second power",
        ),
        (
            "n",
            "return n ** 3",
            "cube a number|cube an integer|cube the input|raise the number to the third power",
        ),
        (
            "n",
            "return 2 * n",
            "double a number|double the input|multiply a number by two|double an integer",
        ),
        (
            "n",
            "return 3 * n",
            "triple a number|triple the input|multiply a number by three|triple an integer",
        ),
        (
            "n",
            "return n + 1",
            "increment a number|add one to a number|increase a number by one|increment an integer",
        ),
        (
            "n",
            "return n - 1",
            "decrement a number|subtract one from a number|decrease a number by one|decrement an integer",
        ),
    ]:
        yield from _names(args, body, names)


def _geometry():
    for args, shapes, measurements in [
        (
            "r",
            "circle",
            {
                "area": "math.pi * r ** 2",
                "circumference": "2 * math.pi * r",
                "perimeter": "2 * math.pi * r",
                "diameter": "2 * r",
            },
        ),
        (
            "d",
            "circle given its diameter",
            {
                "area": "math.pi * d ** 2 / 4",
                "radius": "d / 2",
                "circumference": "math.pi * d",
            },
        ),
        (
            "r",
            "semicircle",
            {"area": "math.pi * r ** 2 / 2", "perimeter": "(math.pi + 2) * r"},
        ),
        (
            "a",
            "square",
            {"area": "a ** 2", "perimeter": "4 * a", "diagonal": "a * math.sqrt(2)"},
        ),
        (
            "a, b",
            "rectangle",
            {
                "area": "a * b",
                "perimeter": "2 * (a + b)",
                "diagonal": "math.hypot(a, b)",
            },
        ),
        (
            "a",
            "equilateral triangle",
            {
                "area": "math.sqrt(3) * a ** 2 / 4",
                "perimeter": "3 * a",
                "height": "math.sqrt(3) * a / 2",
            },
        ),
        (
            "a, b",
            "right triangle",
            {
                "area": "a * b / 2",
                "hypotenuse": "math.hypot(a, b)",
                "perimeter": "a + b + math.hypot(a, b)",
            },
        ),
        ("b, h", "triangle", {"area": "b * h / 2"}),
        ("a, b, c", "triangle", {"perimeter": "a + b + c"}),
        ("a, b, h", "trapezoid|trapezium", {"area": "(a + b) * h / 2"}),
        ("a, b", "rhombus given its diagonals", {"area": "a * b / 2"}),
        ("b, h", "parallelogram", {"area": "b * h"}),
        ("a, b", "parallelogram", {"perimeter": "2 * (a + b)"}),
        ("a, b", "ellipse", {"area": "math.pi * a * b"}),
        (
            "a",
            "regular hexagon",
            {"area": "3 * math.sqrt(3) * a ** 2 / 2", "perimeter": "6 * a"},
        ),
        (
            "a",
            "regular pentagon",
            {
                "area": "math.sqrt(25 + 10 * math.sqrt(5)) * a ** 2 / 4",
                "perimeter": "5 * a",
            },
        ),
        (
            "a",
            "cube",
            {
                "volume": "a ** 3",
                "surface area": "6 * a ** 2",
                "lateral surface area": "4 * a ** 2",
                "space diagonal": "a * math.sqrt(3)",
            },
        ),
        (
            "a, b, c",
            "cuboid|rectangular prism",
            {
                "volume": "a * b * c",
                "surface area": "2 * (a * b + b * c + a * c)",
                "space diagonal": "math.sqrt(a ** 2 + b ** 2 + c ** 2)",
            },
        ),
        (
            "r",
            "sphere",
            {
                "volume": "4 * math.pi * r ** 3 / 3",
                "surface area": "4 * math.pi * r ** 2",
            },
        ),
        (
            "r",
            "hemisphere",
            {
                "volume": "2 * math.pi * r ** 3 / 3",
                "surface area": "3 * math.pi * r ** 2",
                "curved surface area": "2 * math.pi * r ** 2",
            },
        ),
        (
            "r, h",
            "cylinder",
            {
                "volume": "math.pi * r ** 2 * h",
                "surface area": "2 * math.pi * r * (r + h)",
                "lateral surface area": "2 * math.pi * r * h",
            },
        ),
        (
            "r, h",
            "cone",
            {
                "volume": "math.pi * r ** 2 * h / 3",
                "surface area": "math.pi * r * (r + math.hypot(r, h))",
                "lateral surface area": "math.pi * r * math.hypot(r, h)",
                "slant height": "math.hypot(r, h)",
            },
        ),
        ("a, h", "square pyramid", {"volume": "a ** 2 * h / 3"}),
    ]:
        for shape in shapes.split("|"):
            article = "an" if shape[0] in "aeiou" else "a"
            for label, expr in measurements.items():
                yield from _formulas(
                    args,
                    expr,
                    f"{label} of {article} {shape}|{label} of the given {shape}|{label} of {shape}",
                )
    yield from _names(
        "a, b, c",
        "import math\ns = (a + b + c) / 2\nreturn math.sqrt(s * (s - a) * (s - b) * (s - c))",
        "find the area of a triangle given three sides|use heron's formula for triangle area|compute triangle area from the lengths of its sides|calculate the area of a triangle from three sides",
    )
    for expr, names in [
        ("math.hypot(x2 - x1, y2 - y1)", "euclidean distance|straight line distance"),
        ("abs(x2 - x1) + abs(y2 - y1)", "manhattan distance|taxicab distance"),
        ("((x1 + x2) / 2, (y1 + y2) / 2)", "midpoint|middle point"),
        ("(y2 - y1) / (x2 - x1)", "slope|gradient"),
    ]:
        yield from _formulas(
            "x1, y1, x2, y2",
            expr,
            "|".join(n + " between two points" for n in names.split("|")),
        )


def _units():
    for left, right, forward, inverse in [
        ("degrees", "radians", "math.radians(x)", "math.degrees(x)"),
        ("celsius", "fahrenheit", "x * 9 / 5 + 32", "(x - 32) * 5 / 9"),
        ("celsius", "kelvin", "x + 273.15", "x - 273.15"),
        (
            "fahrenheit",
            "kelvin",
            "(x - 32) * 5 / 9 + 273.15",
            "(x - 273.15) * 9 / 5 + 32",
        ),
        ("kilometers", "miles", "x / 1.609344", "x * 1.609344"),
        ("meters", "kilometers", "x / 1000", "x * 1000"),
        ("centimeters", "meters", "x / 100", "x * 100"),
        ("inches", "centimeters", "x * 2.54", "x / 2.54"),
        ("feet", "meters", "x * 0.3048", "x / 0.3048"),
        ("feet", "inches", "x * 12", "x / 12"),
        ("yards", "feet", "x * 3", "x / 3"),
        ("kilograms", "pounds", "x / 0.45359237", "x * 0.45359237"),
        ("kilograms", "grams", "x * 1000", "x / 1000"),
        ("liters", "gallons", "x / 3.785411784", "x * 3.785411784"),
        ("liters", "milliliters", "x * 1000", "x / 1000"),
        ("hours", "seconds", "x * 3600", "x / 3600"),
        ("minutes", "seconds", "x * 60", "x / 60"),
        ("hours", "minutes", "x * 60", "x / 60"),
        ("days", "hours", "x * 24", "x / 24"),
        ("days", "seconds", "x * 86400", "x / 86400"),
        ("weeks", "days", "x * 7", "x / 7"),
        ("kilometers per hour", "meters per second", "x / 3.6", "x * 3.6"),
    ]:
        for a, b, expr in ((left, right, forward), (right, left, inverse)):
            body = ("import math\n" if "math." in expr else "") + "return " + expr
            yield from _names(
                "x",
                body,
                f"convert {a} to {b}|change {a} into {b}|convert from {a} to {b}|express {a} in {b}|convert a value in {a} to {b}|take a value in {a} and return it in {b}",
            )


def _integers():
    for args, expr, names in [
        ("n", "n % 2 == 0", "a number is even|the given integer is even"),
        ("n", "n % 2 != 0", "a number is odd|the given integer is odd"),
        ("n", "n > 0", "a number is positive|an integer is greater than zero"),
        ("n", "n < 0", "a number is negative|an integer is less than zero"),
        ("n", "n == 0", "a number is zero|an integer equals zero"),
        ("n, k", "n % k == 0", "a number is divisible by k|n is a multiple of k"),
        (
            "n",
            "str(n) == str(n)[::-1]",
            "a number is a palindrome|the given integer is palindromic",
        ),
        (
            "n",
            "n >= 0 and math.isqrt(n) ** 2 == n",
            "a number is a perfect square|the given integer is a square",
        ),
        (
            "n",
            "n >= 0 and sum(int(x) ** len(str(n)) for x in str(n)) == n",
            "a number is an armstrong number|the given integer is narcissistic",
        ),
        (
            "n",
            "n % 400 == 0 or n % 4 == 0 and n % 100 != 0",
            "a year is a leap year|the given year is leap",
        ),
        (
            "a, b, c",
            "a + b > c and a + c > b and b + c > a",
            "three sides form a triangle|a triangle is valid given its sides",
        ),
        ("a, b, c", "a == b == c", "three numbers are equal|a triangle is equilateral"),
        (
            "n",
            "len(set(str(abs(n)))) == len(str(abs(n)))",
            "a number has distinct digits|all digits of an integer are unique",
        ),
    ]:
        for variant in names.split("|"):
            body = ("import math\n" if "math." in expr else "") + "return " + expr
            yield from _names(
                args,
                body,
                "|".join(
                    p + variant
                    for p in (
                        "check if ",
                        "check whether ",
                        "determine if ",
                        "test whether ",
                    )
                ),
            )

    for args, body, names in [
        (
            "n",
            "return abs(n) % 10",
            "find the last digit of a number|get the units digit of an integer|return the last digit of an integer|extract the final digit of a number",
        ),
        (
            "n",
            "return int(str(abs(n))[0])",
            "find the first digit of a number|get the leading digit of an integer|return the first digit of an integer|extract the initial digit of a number",
        ),
        (
            "n",
            "return len(str(abs(n)))",
            "count the digits in an integer|find the number of digits in a number|count how many digits a number has|return the digit count of a given integer",
        ),
        (
            "n",
            "return int(str(abs(n))[::-1]) * (-1 if n < 0 else 1)",
            "reverse a number|reverse the digits of an integer|return the reverse of a given number|reverse an integer",
        ),
        (
            "n",
            "return [int(x) for x in str(abs(n))]",
            "split an integer into digits|convert a number into a list of digits|get the digits of a number as a list|extract each digit of an integer",
        ),
        (
            "n",
            "v = 1\nfor i in range(1, n + 1):\n    v *= i\nreturn v",
            "find the factorial of a number|compute n factorial|calculate the factorial of an integer|return the factorial of n|calculate factorial using a loop|find the product of the integers from 1 to n",
        ),
        (
            "n",
            "v = 1\nwhile n > 0:\n    v *= n\n    n -= 1\nreturn v",
            "compute factorial with a while loop|find the factorial of n using a while loop|use a while loop for factorial|calculate factorial using while",
        ),
        (
            "n",
            "a, b = 0, 1\nfor i in range(n):\n    a, b = b, a + b\nreturn a",
            "find the nth fibonacci number|compute fibonacci of n|return the fibonacci number at index n|find the nth term in the fibonacci sequence starting at zero|calculate the nth fibonacci number",
        ),
        (
            "n",
            "a, b = 0, 1\nv = []\nfor i in range(n):\n    v.append(a)\n    a, b = b, a + b\nreturn v",
            "generate the first n fibonacci numbers|return the fibonacci sequence of length n|list n terms of the fibonacci series|generate a fibonacci sequence|create a list of fibonacci numbers",
        ),
        (
            "n",
            "v = []\nfor i in range(n):\n    v.append([1] + [a + b for a, b in zip(v[-1], v[-1][1:])] + [1] if v else [1])\nreturn v",
            "generate pascal's triangle|return n rows of pascal's triangle|build a pascal triangle|construct the first n rows of pascals triangle",
        ),
        (
            "n",
            "i = 0\nwhile i < n:\n    print(i)\n    i += 1",
            "create a while loop|make a while loop|show a while loop|use a while loop to print numbers from 0 to n exclusive|print numbers up to n starting at zero with a while loop",
        ),
        (
            "n",
            "i = 1\nwhile i <= n:\n    print(i)\n    i += 1",
            "print numbers from 1 to n using a while loop|count from one to n with a while loop|use a while loop to print 1 through n|use while to print the first n positive integers",
        ),
        (
            "n",
            "for i in range(n):\n    print(i)",
            "create a for loop|make a for loop|show a for loop|print numbers from zero to n exclusive",
        ),
        (
            "n",
            "for i in range(1, n + 1):\n    print(i)",
            "print numbers from 1 to n|display the first n natural numbers|use a for loop to print 1 through n|print the numbers starting at one and ending at n",
        ),
        (
            "n",
            "while n > 0:\n    print(n)\n    n -= 1",
            "print numbers from n down to 1|use a while loop to count down from n to one|print the first n positive integers in reverse|count down to one using a while loop",
        ),
        (
            "n",
            "return [n * i for i in range(1, 11)]",
            "generate a multiplication table for a number|get the first ten positive multiples of n|return the times table for n|list the multiples of n from one to ten",
        ),
        (
            "n",
            "return [n // 3600, n // 60 % 60, n % 60]",
            "convert seconds to hours minutes and seconds|split seconds into hours minutes seconds|return hours minutes and seconds as a list|break a number of seconds into hours minutes and seconds",
        ),
        (
            "n",
            "return sum(i for i in range(1, n + 1) if i % 3 == 0 or i % 5 == 0)",
            "sum the multiples of 3 or 5 from one to n|find the sum of numbers divisible by three or five up to n|add all multiples of 3 or 5 through n|sum numbers divisible by 3 or 5 from 1 to n",
        ),
    ]:
        yield from _names(args, body, names)


def _compositions():
    """Vary the input, filtering, arithmetic expression and reduction independently."""
    for label, args, source in [
        ("digits of a number", "n", "map(int, str(abs(n)))"),
        ("integers from 1 to n", "n", "range(1, n + 1)"),
        ("integers from a to b inclusive", "a, b", "range(a, b + 1)"),
        ("numbers in a list", "data", "data"),
    ]:
        for kind, pred in [
            ("", ""),
            ("even ", " if x % 2 == 0"),
            ("odd ", " if x % 2 != 0"),
            ("nonzero ", " if x != 0"),
            ("positive ", " if x > 0"),
            ("negative ", " if x < 0"),
            ("", " if x % 3 == 0"),
        ]:
            if kind == "negative " and args == "n":
                continue
            group = kind + label + (" divisible by three" if "3" in pred else "")
            for what, term in [
                ("", "x"),
                ("squares of ", "x ** 2"),
                ("cubes of ", "x ** 3"),
                ("absolute values of ", "abs(x)"),
            ]:
                if term == "abs(x)" and args == "n":
                    continue
                desc = what + group
                gen = f"{term} for x in {source}{pred}"
                for action, expr, names in [
                    (
                        "sum",
                        f"sum({gen})",
                        f"sum the {desc}|find the sum of {desc}|calculate the sum of the {desc}|add up the {desc}",
                    ),
                    (
                        "product",
                        f"math.prod({gen})",
                        f"multiply the {desc} together|find the product of {desc}|calculate the product of the {desc}|return the product of {desc}",
                    ),
                    (
                        "list",
                        f"[{gen}]",
                        f"list the {desc}|return a list of the {desc}|generate the {desc}|collect the {desc} in a list",
                    ),
                    (
                        "max",
                        f"max(({gen}), default=None)",
                        f"return the largest of the {desc}|find the maximum of the {desc}|compute the max of {desc}|get the maximum of {desc}",
                    ),
                    (
                        "min",
                        f"min(({gen}), default=None)",
                        f"return the smallest of the {desc}|find the minimum of the {desc}|compute the min of {desc}|get the minimum of {desc}",
                    ),
                ]:
                    if (
                        action == "product"
                        and group == "integers from 1 to n"
                        and not what
                    ):
                        continue
                    if (
                        action == "max"
                        and what == ""
                        and kind == ""
                        and not pred
                        and label.startswith("integers")
                    ):
                        continue
                    if action == "sum" and desc in (
                        "integers from 1 to n",
                        "squares of integers from 1 to n",
                        "cubes of integers from 1 to n",
                    ):
                        continue
                    body = (
                        ("import math\n" if "math." in expr else "") + "return " + expr
                    )
                    yield from _names(args, body, names)
            if not pred and args == "n":
                continue
            yield from _names(
                args,
                f"return sum(1 for x in {source}{pred})",
                f"count the {group}|find the count of {group}|get the number of {group}|return how many {group} there are",
            )


def pairs():
    yield from _basic()
    yield from _geometry()
    yield from _units()
    yield from _integers()
    yield from _compositions()


if __name__ == "__main__":
    examples = {}
    for prompt, code in pairs():
        assert examples.setdefault(prompt, code) == code, prompt
        compile(code, "<exercise>", "exec")
    # Check a few of this file's authored training targets on valid inputs.
    for prompt, args, expected in (
        ("find the factorial of a number", (0,), 1),
        ("generate the first n fibonacci numbers", (7,), [0, 1, 1, 2, 3, 5, 8]),
        ("calculate the sum of the squares of odd digits of a number", (-132,), 10),
        ("return the largest of the even numbers in a list", ([3, 5],), None),
        ("convert fahrenheit to celsius", (32,), 0),
        ("convert kilometers to meters", (2,), 2000),
        ("check whether a year is a leap year", (1900,), False),
        ("check whether a year is a leap year", (2000,), True),
        ("find the hypotenuse of a right triangle", (3, 4), 5),
    ):
        namespace = {}
        exec(examples[prompt], namespace)
        assert namespace["solve"](*args) == expected, prompt
    print(len(examples), "prompts,", len(set(examples.values())), "distinct sources")
