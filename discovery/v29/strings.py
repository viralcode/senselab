"""Original training exercises for short text and mapping programs.

Each family yields a complete Python function and several descriptions of it.
Only the data generator needs this file. No user text enters generated source.
"""


def _exercises():
    # Single-string operations, plus a few two-input tasks.
    for prompts, expr in [
        (
            "reverse a string|return the string backwards|flip the order of all characters|reverse the given text",
            "s[::-1]",
        ),
        (
            "check if a string is a palindrome|test whether the text reads the same backwards|is the given string palindromic|determine if a word equals its reverse",
            "s == s[::-1]",
        ),
        (
            "count characters in a string|find the length of the given string|how many characters are in the text|return the size of a string",
            "len(s)",
        ),
        (
            "remove duplicate characters from a string|keep the first occurrence of each character|deduplicate letters without changing their order|return a string with repeated characters removed",
            "''.join(dict.fromkeys(s))",
        ),
        (
            "count distinct characters in a string|find the number of unique characters|how many different characters occur in the string|return the size of the character set",
            "len(set(s))",
        ),
        (
            "check whether all characters in a string are unique|is the string an isogram|test if the text contains no repeated characters|does each character occur exactly once",
            "len(s) == len(set(s))",
        ),
        (
            "check if a string contains repeated characters|does any character occur twice or more|test a string for duplicate characters|check for repetition of any character",
            "len(s) != len(set(s))",
        ),
        (
            "find the frequency of each character in a string|count occurrences of all characters|build a dictionary of character counts|return a character frequency table",
            "{x: s.count(x) for x in dict.fromkeys(s)}",
        ),
        (
            "return the first non-repeating character in a string|find the first character that occurs only once|first unique character or None|locate the earliest unrepeated character",
            "next((x for x in s if s.count(x) == 1), None)",
        ),
        (
            "return the first character having a later duplicate|find the leftmost character that occurs more than once|first character with multiple occurrences|which repeated character comes first in the string",
            "next((x for x in s if s.count(x) > 1), None)",
        ),
        (
            "find the first duplicate character encountered scanning left to right|find the character whose second occurrence comes first|return the earliest repeated encounter in a string|read a string until a character repeats and return it",
            "next((x for i, x in enumerate(s) if x in s[:i]), None)",
        ),
        (
            "remove adjacent duplicate characters|collapse runs of identical letters|replace consecutive repeated characters with a single character|compress every run of equal characters to one copy",
            "''.join(x for i, x in enumerate(s) if not i or s[i - 1] != x)",
        ),
        (
            "find the most frequent character in a string|return the most common character|which letter occurs most often in a word|find a character with the highest frequency",
            "max(s, key=s.count, default=None)",
        ),
        (
            "count words in a string|return the number of words in a sentence|how many words are in the text|find the word count of a given sentence",
            "len(s.split())",
        ),
        (
            "count distinct words in a string|number of unique words in a sentence|how many different words occur in the text|count words without duplicates",
            "len(set(s.split()))",
        ),
        (
            "return unique words in order of appearance|remove duplicate words and return a list|list the distinct words in a sentence in original order|deduplicate the words of a string preserving order",
            "list(dict.fromkeys(s.split()))",
        ),
        (
            "return a word frequency dictionary|count occurrences of each word in a sentence|find the frequency of all words in a string|build a word count mapping from text",
            "{x: s.split().count(x) for x in dict.fromkeys(s.split())}",
        ),
        (
            "reverse the order of words in a sentence|reverse words in a string|return a sentence with its words in reverse order|put the last word first and the first word last by reversing the word sequence",
            "' '.join(s.split()[::-1])",
        ),
        (
            "reverse each word in a string|reverse the letters of every word|turn each word in a sentence backwards|reverse individual words without changing word order",
            "' '.join(x[::-1] for x in s.split())",
        ),
        (
            "find the longest word in a sentence|return the word with the most letters|which word is longest in the string|get the longest word of the text",
            "max(s.split(), key=len, default='')",
        ),
        (
            "find the shortest word in a sentence|return the word with the fewest letters|which word is shortest in the string|get the shortest word of the text",
            "min(s.split(), key=len, default='')",
        ),
        (
            "find the length of the longest word|number of letters in the longest word of a sentence|maximum word length in the given text|return the largest word size in a string",
            "max(map(len, s.split()), default=0)",
        ),
        (
            "get the length of the final word|find the length of the last word in a sentence|count characters in the last word|how long is the final word",
            "len(s.split()[-1]) if s.split() else 0",
        ),
        (
            "create an acronym from a sentence|return the uppercase initials of all words|form an abbreviation from the first letters of words|extract capitalized initials from the text",
            "''.join(x[0].upper() for x in s.split())",
        ),
        (
            "make a list of the lengths of words in a sentence|return each word length in order|map the words of a string to their lengths|count the letters in each word of the given text",
            "[len(x) for x in s.split()]",
        ),
        (
            "convert text to lowercase|make all letters small|return the string in lower case|lowercase a given string",
            "s.lower()",
        ),
        (
            "convert text to uppercase|capitalize all letters|return the string in upper case|uppercase a given string",
            "s.upper()",
        ),
        (
            "swap the case of characters in a string|invert uppercase and lowercase letters|toggle case in the given text|change lower case to upper case and vice versa",
            "s.swapcase()",
        ),
        (
            "convert a string to title case|capitalize each word in a sentence|title case the given text|start every word with a capital letter and lowercase the rest",
            "s.title()",
        ),
        (
            "capitalize a string|make the first character uppercase and the others lowercase|return sentence case text|capitalize the first character and lower the rest",
            "s.capitalize()",
        ),
        (
            "strip leading and trailing whitespace|trim both ends of a string|remove spaces at the beginning and end of text|strip whitespace from the ends",
            "s.strip()",
        ),
        (
            "remove all whitespace from a string|delete spaces tabs and newlines|join all words in the text without separators|strip every whitespace character",
            "''.join(s.split())",
        ),
        (
            "normalize whitespace in a string|replace runs of whitespace with single spaces and trim|remove extra spaces between words|separate all words with one space",
            "' '.join(s.split())",
        ),
        (
            "replace spaces with underscores|change each space to an underscore|convert blanks to underscores in a string|substitute an underscore for every space",
            "s.replace(' ', '_')",
        ),
        (
            "convert a sentence to snake case|join lowercased words with underscores|make a lowercase underscore separated name|normalize words into a snake_case identifier",
            "'_'.join(s.lower().split())",
        ),
        (
            "convert snake case to lower camel case|turn an underscore separated name into camelCase|create camel case from a snake_case identifier|remove underscores and capitalize each following word",
            "s.split('_')[0] + ''.join(x.capitalize() for x in s.split('_')[1:])",
        ),
        (
            "check if a string is a pangram|test whether a sentence contains every English letter|are all 26 letters present in the text|determine if the alphabet is covered by a string",
            "set('abcdefghijklmnopqrstuvwxyz') <= set(s.lower())",
        ),
        (
            "check if a string is empty|does the string have zero length|test for an empty string|return true if no characters are present",
            "not s",
        ),
        (
            "remove the first and last characters of a string|strip one character from each end|return the string without its two outer characters|extract the text between the first and last characters",
            "s[1:-1]",
        ),
        (
            "take every second character starting at the first|extract characters at even indices|return alternate characters starting at index zero|keep characters in even positions counting from zero",
            "s[::2]",
        ),
        (
            "take every second character starting at the second|extract characters at odd indices|return alternate characters starting at index one|keep characters in odd positions counting from zero",
            "s[1::2]",
        ),
        (
            "swap the first and last characters of a string|exchange the two end characters of the text|interchange first and last letters|switch the outermost characters",
            "s[-1:] + s[1:-1] + s[:1] if len(s) > 1 else s",
        ),
        (
            "sum the digits in a string|add all decimal digits found in the text|calculate the total of individual digits in a string|find the digit sum ignoring letters",
            "sum(int(x) for x in s if x.isdecimal())",
        ),
        (
            "convert a string to a list of characters|split text into individual characters|list the letters of a word|return all characters as a list",
            "list(s)",
        ),
        (
            "split a string into words|convert a sentence to a list of words|tokenize text on whitespace|extract the words from a sentence as a list",
            "s.split()",
        ),
        (
            "split text into lines|return a list of lines without line endings|divide a multiline string at line breaks|convert lines of text into a list",
            "s.splitlines()",
        ),
        (
            "sort the characters of a string|arrange the letters in alphabetical order|return the string with its characters sorted|order the letters in a word alphabetically",
            "''.join(sorted(s))",
        ),
    ]:
        yield "s", prompts, expr

    for args, prompts, expr in [
        (
            "s, t",
            "check whether two strings are anagrams|determine if one word is a permutation of the other|do the strings contain the same letters with the same counts|test two words for anagrams",
            "sorted(s) == sorted(t)",
        ),
        (
            "s, t",
            "count occurrences of a substring in a string|find how many times a substring occurs without overlap|return the frequency of a given substring|count non-overlapping matches of the second string in the first",
            "s.count(t)",
        ),
        (
            "s, t",
            "count overlapping occurrences of a substring|count every starting position of a substring including overlaps|how many times does a substring appear allowing overlap|count substring matches at all indices",
            "sum(s.startswith(t, i) for i in range(len(s) + 1))",
        ),
        (
            "s, t",
            "find all indices of a substring|list starting positions of every match of the given substring|return all occurrences of a substring as zero based indices|locate all substring matches including overlaps",
            "[i for i in range(len(s) + 1) if s.startswith(t, i)]",
        ),
        (
            "s, t",
            "remove a substring from a string|delete all occurrences of a given character|strip all copies of the second string from the first|replace a specified substring with an empty string",
            "s.replace(t, '')",
        ),
        (
            "s, t",
            "check if a substring is present in a string|test if the first string contains the second|does a given word occur in the text as a substring|check for a specified substring",
            "t in s",
        ),
        (
            "s, t",
            "check whether a string starts with a given prefix|test if a string begins with another string|does the text start with the specified substring|check a prefix of a string",
            "s.startswith(t)",
        ),
        (
            "s, t",
            "check whether a string ends with a given suffix|test if a string ends with another string|does the text finish with the specified substring|check a suffix of a string",
            "s.endswith(t)",
        ),
        (
            "s, t",
            "check whether one string is a rotation of another|test two strings for cyclic equivalence|is the second string a circular shift of the first|determine whether two words differ only by rotation",
            "len(s) == len(t) and t in s + s",
        ),
        (
            "s, t",
            "concatenate two strings|join two words without spaces|append the second string to the first|combine two strings end to end",
            "s + t",
        ),
        (
            "s, t",
            "get common characters of two strings as a set|find the intersection of letters in two words|return the set of characters shared by two strings|which unique characters are in both strings as a set",
            "set(s) & set(t)",
        ),
        (
            "s, old, new",
            "replace a substring with another string|substitute one character for another in a string|replace every occurrence of the old text with new text|change all matches of a specified substring",
            "s.replace(old, new)",
        ),
        (
            "s, n",
            "return the first n characters of a string|take the first n letters of a word|extract a prefix of length n|get the leading n characters",
            "s[:n]",
        ),
        (
            "s, n",
            "delete the character at a given nonnegative index|remove the nth character counting from zero|drop a letter at position n using zero based indexing|cut out the character at index n",
            "s[:n] + s[n + 1:]",
        ),
        (
            "s, n",
            "repeat a string n times|create n copies of a string joined together|duplicate the text a given number of times|concatenate a word with itself n times in total",
            "s * n",
        ),
        (
            "s, n",
            "split a string into chunks of size n|break text into groups of n characters|partition the string into consecutive pieces of length n|return a list of string chunks of given size",
            "[s[i:i + n] for i in range(0, len(s), n)]",
        ),
        (
            "s, n",
            "return all substrings of length n|find every sliding window of n characters|extract all overlapping groups of n letters|list consecutive substrings of size n",
            "[s[i:i + n] for i in range(len(s) - n + 1)]",
        ),
        (
            "s, n",
            "rotate a string left by n positions|shift text circularly to the left by n|move the first n characters to the end cyclically|make n left rotations of a string",
            "s[n % len(s):] + s[:n % len(s)] if s else s",
        ),
        (
            "s, n",
            "rotate a string right by n positions|shift text circularly to the right by n|move the last n characters to the front cyclically|make n right rotations of a string",
            "s[-n % len(s):] + s[:-n % len(s)] if s else s",
        ),
        (
            "s, n",
            "list words longer than n characters|find the words whose lengths exceed a given number|extract words with more than n letters|filter a sentence by word length greater than n",
            "[x for x in s.split() if len(x) > n]",
        ),
    ]:
        yield args, prompts, expr

    for name, alt, cond in [
        ("vowels", "vowel letters", "x.lower() in 'aeiou'"),
        ("consonants", "non-vowel letters", "x.isalpha() and x.lower() not in 'aeiou'"),
        ("digits", "numeric characters", "x.isdigit()"),
        ("letters", "alphabetic characters", "x.isalpha()"),
        ("lowercase letters", "lower case characters", "x.islower()"),
        ("uppercase letters", "capital letters", "x.isupper()"),
        ("whitespace characters", "whitespace symbols", "x.isspace()"),
        ("spaces", "space characters", "x == ' '"),
        ("alphanumeric characters", "letters and digits", "x.isalnum()"),
        ("ASCII characters", "characters in the ASCII range", "x.isascii()"),
        (
            "non-alphanumeric characters",
            "characters other than letters and digits",
            "not x.isalnum()",
        ),
        (
            "non-ASCII characters",
            "characters outside the ASCII range",
            "not x.isascii()",
        ),
    ]:
        yield "s", f"count {name} in a string|how many {alt} are in a given string|find the number of {name} in the text|return the total count of {alt}", f"sum(1 for x in s if {cond})"
        yield "s", f"remove all {name} from a string|delete {alt} from text|strip out the {name}|return the string without {alt}", f"''.join(x for x in s if not ({cond}))"
        yield "s", f"keep only {name} in a string|extract {alt} from text as a string|retain only the {name}|return a string containing just the {alt}", f"''.join(x for x in s if {cond})"
        yield "s", f"list all {name} in a string|extract {alt} from text into a list|build a list of {name} from the string|return the {alt} in a list", f"[x for x in s if {cond}]"
        yield "s", f"check if a string contains any {name}|test for the presence of {alt}|is there at least one of the {name} in the text|does the string include any {alt}", f"any({cond} for x in s)"
        yield "s", f"check if a nonempty string contains only {name}|test if every character is one of the {alt} and the text is nonempty|does the string consist entirely of {name} and have nonzero length|check for a nonempty string made up of {alt}", f"bool(s) and all({cond} for x in s)"
        yield "s", f"find the indices of {name} in a string|list positions of all {alt} starting from zero|return all zero based indices of {name}|where are the {alt} in the given text as a list of indices", f"[i for i, x in enumerate(s) if {cond}]"
        yield "s", f"replace all {name} with asterisks|mask the {alt} of the text with stars|convert each of the {name} into a star|substitute an asterisk for every occurrence of {alt}", f"''.join('*' if {cond} else x for x in s)"

    for phrase, pattern in [
        ("integers without signs", r"[0-9]+"),
        ("signed integers", r"[+-]?[0-9]+"),
        ("runs of lowercase letters", r"[a-z]+"),
        ("runs of uppercase letters", r"[A-Z]+"),
        ("groups of English letters", r"[a-zA-Z]+"),
        ("groups of spaces and tabs", r"[ \t]+"),
        ("words starting with a capital letter", r"\b[A-Z]\w*"),
        ("words beginning with a vowel", r"\b[aeiouAEIOU]\w*"),
        ("words ending in ing", r"\b\w*ing\b"),
        ("words of exactly three word characters", r"\b\w{3}\b"),
        ("ISO dates in YYYY-MM-DD format", r"\b\d{4}-\d{2}-\d{2}\b"),
        ("hashtags including the hash sign", r"#\w+"),
        ("strings enclosed in double quotes without the quotes", r'"([^"]*)"'),
        ("text inside non-nested parentheses", r"\(([^()]*)\)"),
    ]:
        call = f"re.findall({pattern!r}, s)"
        for verb, expr, result in [
            ("extract", call, "as a list of strings"),
            ("count", f"len({call})", "and return the number of matches"),
            ("find", f"bool({call})", "and return a boolean indicating presence"),
        ]:
            prompts = f"{verb} all {phrase} in a string {result}|use regex to {verb} {phrase} {result}|using regular expressions {verb} {phrase} in the text {result}|{verb} matches for {phrase} {result}"
            yield "s", prompts, "import re\nreturn " + expr

    for args, prompts, expr in [
        (
            "d",
            "sum all values in a dictionary|add the values of a mapping|return the total of dictionary values|calculate the sum of the numbers stored as values",
            "sum(d.values())",
        ),
        (
            "d",
            "sum all keys in a dictionary|add the keys of a mapping|return the total of dictionary keys|calculate the sum of numeric keys",
            "sum(d)",
        ),
        (
            "d",
            "find the key with the highest value in a dictionary|return the dictionary key corresponding to the maximum value|which key has the greatest value|get the key of the largest dictionary entry by value",
            "max(d, key=d.get, default=None)",
        ),
        (
            "d",
            "find the key with the lowest value in a dictionary|return the dictionary key corresponding to the minimum value|which key has the smallest value|get the key of the smallest dictionary entry by value",
            "min(d, key=d.get, default=None)",
        ),
        (
            "d",
            "find the largest value of a dictionary|return the maximum dictionary value|what is the highest value in the mapping|get the greatest of the values in a dictionary",
            "max(d.values(), default=None)",
        ),
        (
            "d",
            "find the smallest value of a dictionary|return the minimum dictionary value|what is the lowest value in the mapping|get the least of the values in a dictionary",
            "min(d.values(), default=None)",
        ),
        (
            "d",
            "invert a dictionary|swap the keys and values in a dictionary|reverse a dictionary mapping|make dictionary values into keys and keys into values",
            "{v: k for k, v in d.items()}",
        ),
        (
            "d",
            "convert dictionary keys into a list|list all keys of a dictionary|get keys as a list|return the keys in insertion order as a list",
            "list(d)",
        ),
        (
            "d",
            "convert dictionary values into a list|list all values of a dictionary|get values as a list|return dictionary values in insertion order as a list",
            "list(d.values())",
        ),
        (
            "d",
            "convert a dictionary to a list of tuples|return all key value pairs as a list|make a list of dictionary items|extract key and value tuples from a mapping",
            "list(d.items())",
        ),
        (
            "d",
            "remove keys with None values from a dictionary|filter out null values in a dictionary|drop entries whose values are None|keep only dictionary items with non-null values",
            "{k: v for k, v in d.items() if v is not None}",
        ),
        (
            "d",
            "remove empty lists from a dictionary|drop keys whose values are empty lists|filter out dictionary items containing an empty list|return a dictionary without empty list values",
            "{k: v for k, v in d.items() if v != []}",
        ),
        (
            "d",
            "get unique values from a dictionary as a set|build a set of dictionary values|return a set of distinct values in a mapping|deduplicate dictionary values into a set",
            "set(d.values())",
        ),
        (
            "d",
            "count distinct values of a dictionary|find how many unique values appear in a mapping|return the number of different dictionary values|count unique values across all keys",
            "len(set(d.values()))",
        ),
        (
            "d",
            "count entries in a dictionary|find the length of a dictionary|number of key value pairs in the mapping|how many keys does a dictionary have",
            "len(d)",
        ),
        (
            "d, k",
            "check if a key exists in a dictionary|test for the presence of a specified key|is the given key present in the mapping|check if the dictionary contains a particular key",
            "k in d",
        ),
        (
            "d, v",
            "check if a value exists in a dictionary|test for the presence of a specified value|is the given value present anywhere in the mapping|check if the dictionary contains a particular value",
            "v in d.values()",
        ),
        (
            "d, v",
            "find all keys with a given value|list the dictionary keys associated with a specified value|extract keys where the dictionary value equals the target|reverse lookup a value and return all matching keys in a list",
            "[k for k in d if d[k] == v]",
        ),
        (
            "d, key",
            "remove a key from a dictionary without modifying it|delete a specified dictionary entry in a copy|make a dictionary excluding a given key|filter out a specific key from a mapping",
            "{k: v for k, v in d.items() if k != key}",
        ),
        (
            "a, b",
            "merge two dictionaries|combine two dictionaries preferring the second for duplicate keys|join two mappings|update the first dictionary with the second in a new dictionary",
            "{**a, **b}",
        ),
        (
            "a, b",
            "combine two dictionaries adding values for common keys|sum two numeric dictionaries by key|merge mappings and add matching values|add the values of two dictionaries preserving all keys",
            "{k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}",
        ),
        (
            "a, b",
            "get a set of common dictionary keys|find the intersection of keys of two mappings|return keys in both dictionaries as a set|set of shared keys in two dictionaries",
            "set(a) & set(b)",
        ),
        (
            "a, b",
            "combine two lists into a dictionary|make a dictionary from lists of keys and values|convert two lists to a mapping|zip keys and values into a dictionary",
            "dict(zip(a, b))",
        ),
        (
            "data",
            "convert a list of tuples to a dictionary|build a dictionary from pairs|turn a list of key value pairs into a mapping|make a dictionary from a sequence of pairs",
            "dict(data)",
        ),
        (
            "data",
            "group words by their length|map each word length to the corresponding list of words|build a dictionary of strings grouped by size|categorize a list of strings by length",
            "d = {}\nfor x in data:\n    d.setdefault(len(x), []).append(x)\nreturn d",
        ),
        (
            "data",
            "group words by initial letter|build a mapping of first letters to words|categorize nonempty strings by first character|group a list of words by their first character ignoring empty words",
            "d = {}\nfor x in data:\n    if x:\n        d.setdefault(x[0], []).append(x)\nreturn d",
        ),
        (
            "data",
            "group anagrams from a list of strings|cluster words by their sorted letters|return groups of words which are permutations of one another|make a list of groups of anagrams",
            "d = {}\nfor x in data:\n    d.setdefault(''.join(sorted(x)), []).append(x)\nreturn list(d.values())",
        ),
        (
            "data",
            "count occurrences of each item in a list|make a frequency dictionary from a list|count the frequency of elements in a sequence|build a mapping from items to their counts",
            "d = {}\nfor x in data:\n    d[x] = d.get(x, 0) + 1\nreturn d",
        ),
    ]:
        yield args, prompts, expr

    for order, reverse in [("ascending", ""), ("descending", ", reverse=True")]:
        for key, index in [("key", 0), ("value", 1)]:
            sort = f"sorted(d.items(), key=lambda x: x[{index}]{reverse})"
            for suffix, expr in [
                ("a dictionary", f"dict({sort})"),
                ("a list of tuples", sort),
                ("a list of keys", f"[k for k, v in {sort}]"),
            ]:
                prompts = f"sort a dictionary by {key} in {order} order and return {suffix}|arrange dictionary items in {order} order of {key} as {suffix}|order a mapping by {key} {order} and output {suffix}|return {suffix} for a dictionary sorted by {key} in {order} order"
                yield "d", prompts, expr

    for condition, test in [
        ("all words", ""),
        ("nonempty words", " if x"),
        ("words with more than three letters", " if len(x) > 3"),
        ("words with an even length", " if len(x) % 2 == 0"),
        ("words with an odd length", " if len(x) % 2"),
        ("words starting with a vowel", " if x and x[0].lower() in 'aeiou'"),
        ("words ending in a vowel", " if x and x[-1].lower() in 'aeiou'"),
        ("words beginning with a capital letter", " if x and x[0].isupper()"),
        ("words containing a digit", " if any(c.isdigit() for c in x)"),
        ("alphabetic words", " if x.isalpha()"),
        ("palindromic words", " if x == x[::-1]"),
    ]:
        for action, value in [
            ("convert them to uppercase", "x.upper()"),
            ("convert them to lowercase", "x.lower()"),
            ("reverse each word", "x[::-1]"),
            ("capitalize each word", "x.capitalize()"),
            ("trim whitespace from each", "x.strip()"),
            ("leave each unchanged", "x"),
        ]:
            items = f"[{value} for x in data{test}]"
            for outcome, expr in [
                ("return a list", items),
                ("sort the results alphabetically", f"sorted({items})"),
                ("join with spaces", f"' '.join({items})"),
                ("join with commas", f"','.join({items})"),
                ("remove duplicates preserving order", f"list(dict.fromkeys({items}))"),
            ]:
                prompts = f"keep {condition} then {action} then {outcome}|select {condition} from the list, {action} and {outcome}|from a list of strings take {condition}, {action}, then {outcome}|given a word list retain {condition} and {action} before you {outcome}"
                yield "data", prompts, expr


def pairs():
    """Yield lowercase task descriptions and executable source."""
    for args, prompts, expr in _exercises():
        body = expr if "\n" in expr else "return " + expr
        code = f"def solve({args}):\n    " + body.replace("\n", "\n    ") + "\n"
        for q in prompts.split("|"):
            yield q, code


def _check():
    examples = dict(pairs())
    assert len(examples) == sum(1 for _ in pairs())
    for code in set(examples.values()):
        compile(code, "<exercise>", "exec")
    # Smoke tests execute only authored expressions in this module.
    for q, args, expected in [
        ("remove adjacent duplicate characters", ("abbbacc",), "abac"),
        (
            "find the frequency of each character in a string",
            ("abba",),
            {"a": 2, "b": 2},
        ),
        (
            "check if a string is a pangram",
            ("The quick brown fox jumps over the lazy dog",),
            True,
        ),
        ("rotate a string right by n positions", ("abc", 5), "bca"),
        (
            "extract all signed integers in a string as a list of strings",
            ("a-11x+5",),
            ["-11", "+5"],
        ),
        (
            "group anagrams from a list of strings",
            (["opt", "hi", "pot"],),
            [["opt", "pot"], ["hi"]],
        ),
        (
            "keep palindromic words then convert them to uppercase then join with spaces",
            (["aba", "tab", "bob"],),
            "ABA BOB",
        ),
    ]:
        env = {}
        exec(examples[q], env)
        assert env["solve"](*args) == expected, q
    print(len(examples), "prompts", len(set(examples.values())), "programs")


if __name__ == "__main__":
    _check()
