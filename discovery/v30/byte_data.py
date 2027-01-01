"""Small original training set. Descriptions share targets, not evaluation inputs."""
# Each target takes data followed by optional additional arguments.
TASKS = {
    "trim": (
        "strip and lowercase a string|trim spaces and convert text to lowercase|normalize a line to lower case without leading and trailing spaces|remove whitespace at both ends then lowercase the text",
        "return data.strip().lower()",
    ),
    "hist": (
        "count word frequencies ignoring case|make a lowercase word histogram|count each word in a sentence in lower case|build a case insensitive dictionary of word counts",
        """counts = {}
for word in data.lower().split():
    counts[word] = counts.get(word, 0) + 1
return counts""",
    ),
    "pal": (
        "is the string a palindrome ignoring punctuation and case|check if text reads the same forwards and backwards|test for a palindrome using only letters and digits|case insensitive palindrome check",
        """s = ''.join(c.lower() for c in data if c.isalnum())
return s == s[::-1]""",
    ),
    "flat": (
        "flatten nested lists recursively|unpack multiple levels of lists|flatten a list of lists to any depth|turn deep nested lists into one flat list",
        """out = []
for item in data:
    if isinstance(item, list):
        out.extend(solve(item))
    else:
        out.append(item)
return out""",
    ),
    "chunks": (
        "split a list into chunks of k|group entries into batches of size k|break a sequence into groups of k elements|divide list into consecutive batches",
        """if k < 1:
    raise ValueError('positive size required')
return [data[i:i+k] for i in range(0, len(data), k)]""",
        "k",
    ),
    "balanced": (
        "check balanced parentheses|are opening and closing parentheses matched|validate round brackets|test if parentheses are balanced in text",
        """depth = 0
for c in data:
    if c == '(':
        depth += 1
    if c == ')':
        depth -= 1
    if depth < 0:
        return False
return depth == 0""",
    ),
    "common": (
        "intersection of two lists in order|find distinct elements common to two sequences|keep unique values present in both lists|common entries without duplicates",
        "return list(dict.fromkeys(x for x in data if x in other))",
        "other",
    ),
    "spread": (
        "range of the values|difference between the largest and smallest number|subtract the minimum from the maximum|distance from lowest to highest",
        "return max(data) - min(data) if data else None",
    ),
    "running": (
        "calculate cumulative sums|running totals of the numbers|list of prefix sums|return the running sum for every position",
        """total = 0
out = []
for x in data:
    total += x
    out.append(total)
return out""",
    ),
    "diff": (
        "successive differences of the list|difference between consecutive numbers|subtract the previous entry from the current one|compute adjacent differences",
        "return [b - a for a, b in zip(data, data[1:])]",
    ),
    "groups": (
        "group words by length|bucket the strings by how long they are|map lengths to lists of words|group text entries by string size",
        """out = {}
for word in data:
    out.setdefault(len(word), []).append(word)
return out""",
    ),
    "temp": (
        "convert fahrenheit to celsius|fahrenheit temperature in degrees celsius|convert from fahrenheit into centigrade|express fahrenheit in celsius",
        "return (data - 32) * 5 / 9",
    ),
    "median": (
        "median value|middle number after sorting|compute the statistical median|calculate median of an array",
        """if not data:
    return None
s = sorted(data)
m = len(s) // 2
return s[m] if len(s) % 2 else (s[m-1] + s[m]) / 2""",
    ),
    "binary": (
        "binary search sorted array|locate target using binary search|index by bisection in sorted list|binary search for the target index",
        """lo, hi = 0, len(data)
while lo < hi:
    mid = (lo + hi) // 2
    if data[mid] < target:
        lo = mid + 1
    else:
        hi = mid
return lo if lo < len(data) and data[lo] == target else -1""",
        "target",
    ),
    "gcd": (
        "greatest common divisor of two integers|compute gcd|find highest common factor|use euclidean algorithm for gcd",
        """while other:
    data, other = other, data % other
return abs(data)""",
        "other",
    ),
    "prime": (
        "is the number prime|primality test|check if integer is a prime number|determine whether input is prime",
        """if data < 2:
    return False
i = 2
while i * i <= data:
    if data % i == 0:
        return False
    i += 1
return True""",
    ),
    "pairs": (
        "all distinct unordered pairs of values|combinations of two unique elements|generate all pairs without duplicates|return unique pairs from the list",
        """a = list(dict.fromkeys(data))
return [[x, y] for i, x in enumerate(a) for y in a[i+1:]]""",
    ),
    "transpose": (
        "transpose a matrix|flip rows and columns|convert columns into rows|matrix transpose",
        "return [list(row) for row in zip(*data)]",
    ),
    "mode": (
        "mode of the numbers|most frequent element|item with the highest frequency|which value appears most often",
        """freq = {}
for x in data:
    freq[x] = freq.get(x, 0) + 1
return max(freq, key=freq.get) if freq else None""",
    ),
    "words": (
        "reverse word order in sentence|put the last word first and reverse the rest|reverse order of words in a string|read the words backwards without changing their spelling",
        "return ' '.join(data.split()[::-1])",
    ),
    "digits": (
        "strip digits from text|remove numbers from a string|drop all numeric characters",
        "return ''.join(c for c in data if not c.isdigit())",
    ),
    "unique": (
        "first non repeating character|first unique character in text|first character that occurs once",
        "return next((c for c in data if data.count(c) == 1), None)",
    ),
    "fact": (
        "factorial of n|factorial of a nonnegative integer|calculate factorial",
        """if data < 0:
    raise ValueError('nonnegative required')
result = 1
for i in range(2, data + 1):
    result *= i
return result""",
    ),
    "normalize": (
        "standardize whitespace|collapse repeated spaces|turn runs of whitespace into single spaces",
        "return ' '.join(data.split())",
    ),
    "sortword": (
        "sort strings by length|sort words from shortest to longest|order the strings by size",
        "return sorted(data, key=len)",
    ),
    "neg": (
        "sum negative numbers|add up only negative values|total entries below zero",
        "return sum(x for x in data if x < 0)",
    ),
    "odd": (
        "sum odd numbers|total the odd integers|add up odd values",
        "return sum(x for x in data if x % 2)",
    ),
    "even": (
        "sum even numbers|add the even integers|total the even values",
        "return sum(x for x in data if x % 2 == 0)",
    ),
    "pos": (
        "sum positive numbers|total positive entries|add up values above zero",
        "return sum(x for x in data if x > 0)",
    ),
    "roman": (
        "replace hyphens with spaces|turn dashes into spaces|swap hyphens for blanks",
        "return data.replace('-', ' ')",
    ),
    "cubes": (
        "cube each number|calculate the cubes|raise each value to the third power",
        "return [x ** 3 for x in data]",
    ),
    "reversecase": (
        "swap letter case|toggle uppercase and lowercase characters|invert the case of the letters",
        "return data.swapcase()",
    ),
    "pascal": (
        "capitalize each word|title case a string|convert to title case",
        "return data.title()",
    ),
    "vowels": (
        "count vowels|how many vowels in this string|number of vowels in text",
        "return sum(c in 'aeiou' for c in data.lower())",
    ),
    "filter": (
        "remove blank strings|drop empty strings and whitespace|strip out blank lines",
        "return [s for s in data if s.strip()]",
    ),
}


def source(key):
    _, body, *args = TASKS[key]
    return (
        "def solve("
        + ", ".join(["data"] + args)
        + "):\n"
        + "\n".join("    " + line for line in body.splitlines())
        + "\n"
    )
