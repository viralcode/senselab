"""Authoring and split generation only. Nothing in this file runs in Studio."""
import ast
import hashlib
import random
import re

# The target's $i references the ith numerical span of the prompt. Both Python
# punctuation and whitespace are emitted by the model, including the signature.
TOKEN = r"[ \t]+|\n|[a-zA-Z_][a-zA-Z_0-9]*|\$\d+|\d+|==|!=|>=|<=|\*\*|//|[^\s]"
WORD = r"[a-z]+|\d+|[()]"


def lex(text):
    return re.findall(WORD, text.lower())


def canonical(code):
    # Ignore number changes and variable names. Keep control flow, builtins,
    # operators and the structure of expressions.
    tree = ast.parse(code)

    class Skeleton(ast.NodeTransformer):
        def visit_Constant(self, n):
            if isinstance(n.value, int):
                n.value = 0
            return n

        def visit_Name(self, n):
            if n.id not in {
                "sum",
                "len",
                "min",
                "max",
                "abs",
                "set",
                "list",
                "sorted",
                "range",
                "enumerate",
            }:
                n.id = "v"
            return n

        def visit_arg(self, n):
            n.arg = "v"
            return n

    # Freeze the representation used on the original 3.12 training machine.
    # Newer ast.dump omits empty lists and Load contexts, while 3.11 lacks
    # type_params. Either difference would silently move test shapes to train.
    def serialize(x):
        if isinstance(x, list):
            return "[" + ", ".join(map(serialize, x)) + "]"
        if not isinstance(x, ast.AST):
            return repr(x)
        fields = [
            k + "=" + serialize(v)
            for k, v in ast.iter_fields(x)
            if v is not None or (k == "value" and isinstance(x, ast.Constant))
        ]
        if isinstance(x, ast.FunctionDef) and "type_params" not in x._fields:
            fields.append("type_params=[]")
        return type(x).__name__ + "(" + ", ".join(fields) + ")"

    return serialize(Skeleton().visit(tree))


def shape(code):
    return hashlib.sha256(canonical(code).encode()).hexdigest()


def split(key):
    v = int(key[:8], 16) % 10
    return "test" if v == 0 else "validation" if v == 1 else "train"


def sample(r, novel=False, long=False):
    choose = r.choice
    kind = choose(["fold"] * 6 + ["rank"] * 3 + ["arithmetic"] * 3)
    prefix = choose(
        [
            "",
            "",
            "please ",
            "write a Python function to ",
            "write a function that will ",
            "given a list of numbers, " if kind != "arithmetic" else "given x and y, ",
            "can you ",
        ]
    )

    def choice(s):
        return choose(s.split("|"))

    nums = r.sample(range(31, 98) if novel else range(2, 20), 8)
    numbers = []

    def val():
        n = nums[len(numbers)]
        numbers.append(str(n))
        return str(n), "$" + str(len(numbers) - 1)

    def expression(label, source, level):
        for _ in range(level):
            op = choose(
                ["square", "cube", "magnitude", "negate", "double", "+", "-", "*", "%"]
            )
            if op == "square":
                label, source = (
                    choice("the square of |square of ") + label,
                    "(" + source + " ** 2)",
                )
            elif op == "cube":
                label, source = (
                    choice("the cube of |cube of ") + label,
                    "(" + source + " ** 3)",
                )
            elif op == "magnitude":
                label, source = (
                    choice(
                        "the absolute value of |the magnitude of |absolute value of "
                    )
                    + label,
                    "abs(" + source + ")",
                )
            elif op == "negate":
                label, source = "the negative of " + label, "(-" + source + ")"
            elif op == "double":
                label, source = choice("twice |double ") + label, "(2 * " + source + ")"
            else:
                a, b = val()
                word = {"+": "plus", "-": "minus", "*": "times", "%": "modulo"}[op]
                label, source = (
                    "(" + label + " " + word + " " + a + ")",
                    "(" + source + " " + op + " " + b + ")",
                )
        return label, source

    if kind == "arithmetic":
        # Prefix wording plus bracketed phrases disambiguate operand order.
        k = choose([0, 1, 1, 2]) + (1 if long else 0)
        m = choose([0, 1, 1, 2]) + (1 if long else 0)
        a, b = choose([("x", "y"), ("y", "x")])
        left, L = expression(a, a, k)
        right, R = expression(b, b, m)
        title, op = choose(
            [
                ("sum", "+"),
                ("product", "*"),
                ("difference", "-"),
                ("maximum", "max"),
                ("minimum", "min"),
                ("absolute difference", "abs"),
            ]
        )
        expr = (
            "(" + L + " " + op + " " + R + ")"
            if op in ["+", "-", "*"]
            else "abs(" + L + " - " + R + ")"
            if op == "abs"
            else op + "(" + L + ", " + R + ")"
        )
        question = (
            prefix
            + choice("return the |find the |compute the |calculate the ")
            + title
            + " of "
            + left
            + " and "
            + right
        )
        code = "def solve(x, y):\n    return " + expr + "\n"
    else:
        singular = choice("number|value|element|integer|entry")
        plural = {"entry": "entries"}.get(singular, singular + "s")
        rank = kind == "rank"
        if rank:
            order = choose(
                [
                    "largest",
                    "greatest",
                    "highest",
                    "biggest",
                    "smallest",
                    "lowest",
                    "least",
                ]
            )
            high = order in ("largest", "highest", "greatest", "biggest")
            distinct = choose([True, False])
            if r.random() < 0.16:
                n, prompt_k = r.choice([("k", "kth"), ("k", "k-th")])
            elif r.random() < 0.27:
                title, n = val()
                prompt_k = choice("rank |number ") + title
            else:
                pos = choose([2, 2, 2, 3, 4, 5])
                prompt_k, n = ["", "", "second", "third", "fourth", "fifth"][pos], str(
                    pos
                )
            question = (
                prefix
                + choice("find the |get the |return the |select the |")
                + prompt_k
                + " "
                + order
                + " "
                + (choice("distinct |unique ") if distinct else "")
                + singular
            )
        else:
            title, fn = choose(
                [
                    ("sum|total", "sum"),
                    ("list|values", "list"),
                    ("maximum|largest", "max"),
                    ("minimum|smallest", "min"),
                    ("count|number", "len"),
                    ("sorted list|ascending list", "sorted"),
                ]
            )
            question = (
                prefix
                + choice("return the |get the |compute the |find the |")
                + choice(title)
                + " of "
            )
        if rank:
            expr = "x"
            if r.random() < 0.36:
                goal, expr = expression("each " + singular, "x", 1)
                question += " after taking " + goal
        else:
            level = choose([0, 1, 1, 2]) + (1 if long else 0)
            label, expr = expression("each " + singular, "x", level)
            question += label if level else plural
        conditions = []
        count = 3 if long else choose([0, 0, 1, 1, 2] if rank else [0, 1, 1, 1, 2, 2])
        available = ["parity", "sign", "limit", "multiple"]
        for j, key in enumerate(r.sample(available, count)):
            if key == "sign":
                words, cond = choose(
                    [
                        ("positive|above zero|greater than zero", "x > 0"),
                        ("negative|below zero|less than zero", "x < 0"),
                        ("nonzero|not zero", "x != 0"),
                    ]
                )
            elif key == "parity":
                words, cond = choose([("odd", "x % 2 != 0"), ("even", "x % 2 == 0")])
            elif key == "multiple":
                num, literal = val()
                words, cond = "divisible by " + num, "x % " + literal + " == 0"
            else:
                num, literal = val()
                w, o = choose(
                    [
                        ("above|greater than", ">"),
                        ("below|less than", "<"),
                        ("at least|no less than", ">="),
                        ("at most|no more than", "<="),
                        ("not equal to", "!="),
                    ]
                )
                words, cond = choice(w) + " " + num, "x " + o + " " + literal
            question += (
                " and "
                if j
                else choice(
                    " where the input is | keeping only inputs that are | for inputs that are | if the original value is "
                )
            ) + choice(words)
            conditions.append(cond)
        if rank:
            if not distinct:
                question += choice(
                    " including duplicates| counting repeats| with duplicates| counting duplicates"
                )
            question += choice("| without sorting| without using sort| in one pass")
            limit = "min" if high else "max"
            code = "def solve(data" + (", k" if n == "k" else "") + "):\n"
            if n == "k":
                code += "    if k < 1:\n        return None\n"
            else:
                code += "    k = " + n + "\n"
            code += "    best = []\n    for x in data:\n"
            if conditions:
                code += (
                    "        if not ("
                    + " and ".join(conditions)
                    + "):\n            continue\n"
                )
            if expr != "x":
                code += "        x = " + expr + "\n"
            if distinct:
                code += "        if x in best:\n            continue\n"
            code += "        if len(best) < k:\n            best.append(x)\n"
            code += (
                "        elif x "
                + (">" if high else "<")
                + " "
                + limit
                + "(best):\n            best[best.index("
                + limit
                + "(best))] = x\n"
            )
            code += "    return " + limit + "(best) if len(best) == k else None\n"
        else:
            inside = (
                "["
                + expr
                + " for x in data"
                + (" if " + " and ".join(conditions) if conditions else "")
                + "]"
            )
            result = (
                inside
                if fn == "list"
                else fn
                + "("
                + inside
                + (", default=None" if fn in ["min", "max"] else "")
                + ")"
            )
            code = "def solve(data):\n    return " + result + "\n"
    question = question.strip()
    actual = re.sub(r"\$(\d+)", lambda m: numbers[int(m[1])], code)
    assert re.findall(r"\d+", question) == numbers
    return dict(q=question, target=code, code=actual, task=kind)


def rows(section, count, seed, novel=False, long=False):
    r = random.Random(seed)
    data = []
    used = set()
    groups = set()
    cache = {}
    while len(data) < count:
        item = sample(r, novel, long)
        if item["q"] in used:
            continue
        token = re.sub(r"\d+", "0", item["code"])
        if token not in cache:
            cache[token] = shape(item["code"])
        key = cache[token]
        if split(key) != section:
            continue
        if section != "train" and key in groups:
            continue
        used.add(item["q"])
        groups.add(key)
        item["shape"] = key
        data.append(item)
    return data


def paraphrase(r):
    """An alternative training grammar with different word orders.
    The same code fingerprint split applies here, including validation.
    """
    choose = r.choice

    def anyof(words):
        return choose(words.split("|"))

    task = choose(["fold"] * 5 + ["rank"] * 2 + ["arithmetic"] * 3)
    prefix = anyof(
        "||please |could you |can you |write a function to |in python |given a list |write python code to |"
    )
    if task == "arithmetic":
        prefix = prefix.replace("given a list ", "given x and y ")

        def side(variable):
            return choose(
                [
                    (variable, variable),
                    (variable, variable),
                    (
                        anyof("the square of |square of ") + variable,
                        f"({variable} ** 2)",
                    ),
                    (variable + " squared", f"({variable} ** 2)"),
                    (variable + " cubed", f"({variable} ** 3)"),
                    ("the cube of " + variable, f"({variable} ** 3)"),
                    (anyof("twice |double ") + variable, f"(2 * {variable})"),
                    (
                        anyof("the absolute value of |the magnitude of ") + variable,
                        f"abs({variable})",
                    ),
                ]
            )

        a, b = choose([("x", "y"), ("y", "x")])
        l, L = side(a)
        h, H = side(b)
        operation = choose(["+", "-", "*", "max", "min", "abs"])
        lead = anyof("find |return |what is |compute |give me |calculate |evaluate |")
        if operation == "abs":
            question = (
                lead
                + anyof("the distance between |the absolute difference between ")
                + l
                + " and "
                + h
            )
            expr = f"abs({L} - {H})"
        elif operation in ("max", "min"):
            question = (
                lead
                + anyof(
                    "the larger of |the bigger of |the maximum of "
                    if operation == "max"
                    else "the lesser of |the smaller of |the minimum of "
                )
                + l
                + " and "
                + h
            )
            expr = f"{operation}({L}, {H})"
        else:
            question = choose(
                [
                    lead
                    + l
                    + {"+": " plus ", "-": " minus ", "*": " times "}[operation]
                    + h,
                    {
                        "+": "add " + l + " to " + h,
                        "-": "subtract " + h + " from " + l,
                        "*": "multiply " + l + " by " + h,
                    }[operation],
                    lead
                    + "the "
                    + {"+": "sum", "-": "difference", "*": "product"}[operation]
                    + " of "
                    + l
                    + " and "
                    + h,
                ]
            )
            expr = f"({L} {operation} {H})"
        q = prefix + question
        code = "def solve(x, y):\n    return " + expr + "\n"
        return dict(q=q, task=task, target=code, code=code)
    name = anyof("number|integer|value|element")
    lead = anyof("|return |give me |get |find |what is |take |show me |select ")
    count = choose([0, 1, 1, 1, 2])
    front = []
    rear = []
    for t in r.sample(["sign", "parity", "threshold", "multiple"], count):
        if t == "sign":
            front.append(
                choose(
                    [
                        ("positive", "x > 0"),
                        ("negative", "x < 0"),
                        ("nonzero", "x != 0"),
                    ]
                )
            )
        elif t == "parity":
            front.append(choose([("odd", "x % 2 != 0"), ("even", "x % 2 == 0")]))
        elif t == "multiple":
            rear.append(("divisible by", "x % $ == 0"))
        else:
            rear.append(
                choose(
                    [
                        (
                            anyof("over|above|greater than|bigger than|larger than"),
                            "x > $",
                        ),
                        (anyof("under|below|less than|smaller than"), "x < $"),
                        ("at least", "x >= $"),
                        ("at most", "x <= $"),
                        ("different from", "x != $"),
                    ]
                )
            )
    left = " ".join(a for a, _ in front)
    tests = [b for _, b in front]
    numbers = []
    phrases = []
    for i, (a, b) in enumerate(rear):
        numbers.append(str(r.randint(2, 19)))
        phrases.append(a + " " + numbers[-1])
        tests.append(b.replace("$", "$" + str(i)))
    adj = left + " " if left else ""
    tail = " " + " and ".join(phrases) if phrases else ""
    qual = " and ".join(tests)
    if task == "rank":
        k = choose([2, 2, 3, 4, 5])
        order = choose(["highest", "largest", "biggest", "smallest", "lowest"])
        high = order in ("highest", "largest", "biggest")
        distinct = choose([False, True])
        word = anyof("unique |distinct ") if distinct else ""
        suffix = anyof(
            "| with repeats| including duplicates| duplicates count| counting duplicates"
        )
        if distinct:
            suffix = ""
            if r.random() < 0.35:
                word = ""
                suffix = anyof(
                    " with no duplicates| ignoring repeats| ignoring duplicates| skipping duplicates"
                )
        q = (
            prefix
            + lead
            + "the "
            + ["", "", "second", "third", "fourth", "fifth"][k]
            + " "
            + order
            + " "
            + word
            + adj
            + name
            + tail
            + suffix
            + anyof("| without sorting| in one pass")
        )
        bound = "min" if high else "max"
        code = f"def solve(data):\n    k = {k}\n    best = []\n    for x in data:\n"
        if qual:
            code += f"        if not ({qual}):\n            continue\n"
        if distinct:
            code += "        if x in best:\n            continue\n"
        code += "        if len(best) < k:\n            best.append(x)\n"
        code += f"        elif x {'>' if high else '<'} {bound}(best):\n            best[best.index({bound}(best))] = x\n"
        code += f"    return {bound}(best) if len(best) == k else None\n"
    else:
        action = choose(["sum", "sum", "max", "min", "list", "list", "len", "sorted"])
        transform = choose(
            ["x", "x", "x", "(x ** 2)", "(x ** 3)", "abs(x)", "(2 * x)"]
            if action != "len"
            else ["x"]
        )
        obj = anyof("|all |all the |the ") + adj + name + "s" + tail
        if (
            len(rear) == 1
            and rear[0][0] == "divisible by"
            and not front
            and r.random() < 0.4
        ):
            obj = anyof("|the |all ") + "multiples of " + numbers[0]
        if transform != "x":
            obj = (
                anyof("the |")
                + {
                    "(x ** 2)": "squares of ",
                    "(x ** 3)": "cubes of ",
                    "abs(x)": anyof("magnitudes of |absolute values of "),
                    "(2 * x)": "doubles of ",
                }[transform]
                + obj
            )
        q = (
            prefix
            + {
                "sum": choose(
                    [
                        lead + anyof("the total of |the sum of "),
                        "add up ",
                        "add ",
                        "sum ",
                        "total ",
                    ]
                ),
                "len": anyof(
                    "how many |count |find the number of |return the count of "
                ),
                "max": lead + anyof("the maximum of |the biggest of |the largest of "),
                "min": lead + anyof("the minimum of |the smallest of "),
                "sorted": anyof(
                    "sort |return a sorted list of |sort in ascending order "
                ),
                "list": choose(
                    [
                        "list ",
                        "keep just ",
                        "keep only ",
                        "give me ",
                        "return ",
                        "return a list of ",
                    ]
                ),
            }[action]
            + obj
        )
        if action == "list" and transform != "x" and r.random() < 0.5:
            q = (
                prefix
                + {
                    "(x ** 2)": "square ",
                    "(x ** 3)": "cube ",
                    "abs(x)": "take the absolute value of ",
                    "(2 * x)": "double ",
                }[transform]
                + anyof("all |the |")
                + adj
                + name
                + "s"
                + tail
            )
        body = f"[{transform} for x in data" + (" if " + qual if qual else "") + "]"
        expr = (
            body
            if action == "list"
            else action
            + "("
            + body
            + (", default=None" if action in ("min", "max") else "")
            + ")"
        )
        code = "def solve(data):\n    return " + expr + "\n"
    assert re.findall(r"\d+", q) == numbers
    actual = re.sub(r"\$(\d+)", lambda m: numbers[int(m[1])], code)
    return dict(q=q, task=task, target=code, code=actual)


def mixed(data, n, seed=431):
    """Add language variation and empty-target negatives only to the training split."""
    r = random.Random(seed)
    result = list(data)
    used = {t["q"] for t in data}
    while len(result) < len(data) + n:
        t = paraphrase(r)
        if t["q"] in used:
            continue
        t["shape"] = shape(t["code"])
        if split(t["shape"]) != "train":
            continue
        used.add(t["q"])
        result.append(t)
    # Teach end-of-sequence on incomplete or out-of-domain prompts.
    for _ in range(n // 12):
        q = (
            r.choice(
                [
                    "find the ",
                    "write a program to ",
                    "",
                    "please ",
                    "give me ",
                    "return ",
                    "compute ",
                    "i need ",
                ]
            )
            + r.choice(
                [
                    "sum of words",
                    "open a website",
                    "print a sentence",
                    "reverse a list",
                    "mean",
                    "median",
                    "mode",
                    "prime factors",
                    "even index",
                    "weighted average",
                    "standard deviation",
                    "middle number",
                    "all names",
                    "print",
                    "determinant",
                    "maximum length",
                    "unique names",
                    "write code",
                    "product of numbers",
                    "second word",
                    "server",
                    "generate",
                    "nth term",
                    "number of words",
                    "reverse",
                    "sort alphabetically",
                    "count letters",
                    "total length",
                    "sum of strings",
                    "first item",
                    "convert a date",
                    "python loop",
                    "print numbers",
                    "all the items except",
                    "a function",
                    "hello world",
                    "first three",
                    "last number",
                    "odd position",
                    "remove spaces",
                    "every other number",
                    "sum of digits",
                    "factorial",
                    "without",
                    "a program",
                    "search a file",
                    "minimum cost",
                    "strings",
                    "fibonacci",
                    "email",
                    "dictionary",
                    "key",
                    "all possible pairs",
                ]
            )
            + r.choice(["", "", " in python", " from the list", " for me"])
        )
        if q not in used:
            result.append(dict(q=q, target="", code="", task="none", shape=None))
            used.add(q)
    return result
