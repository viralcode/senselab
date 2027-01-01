"""Authored sequence exercises for training. No task text is used at inference.

The contracts assume inputs matching the description, nonempty collections for
extrema/means and sufficient elements for indexed operations. Unless otherwise
specified, elements are finite numbers and indices are zero based. The matrix
exercises use rectangular lists of lists.
"""

import ast


def _rows(args, text):
    for line in text.strip().splitlines():
        expr, *questions = line.strip().split("|")
        code = f"def solve({args}):\n    return {expr}\n"
        for question in questions:
            yield question, code


def _basics():
    yield from _rows(
        "data",
        """
len(data)|find the length of a list|count the elements in an array|how many items does this tuple have|calculate list size
len(set(data))|count distinct values in a list|how many different elements are there in the array|count unique items in a tuple|get the number of distinct entries
data[0]|get the first element of a list|return the first item in a tuple|take the head of an array|select the initial value in the sequence
data[-1]|get the last element in a list|find the final value of a tuple|return the last item in an array|take the end element in a sequence
data[1]|find the second element in a list|get the item at index one of an array|return the second value in a tuple|take the second entry of a sequence
data[-2]|get the second last element of a list|find the penultimate value in an array|take the second item from the right in a tuple|return the next to last entry in a list
data[len(data) // 2]|get the middle element of a list rounding right|find the center of an odd length list|return the middle item of an odd sized array|take the right middle value from the sequence
data[1:]|remove the first element from the list|drop the head of an array|return all but the first item of a tuple|slice off the first entry of a list
data[:-1]|remove the last element from a list|drop the final value of the array|return all except the last entry in a tuple|slice off the last item of a list
data[1:-1]|remove first and last elements from a list|drop both ends of an array|return the interior of a tuple|slice away the outer two items of a list
data[::-1]|reverse a list|reverse the elements of a tuple|put the array in reverse order|read the input sequence backwards
data[::2]|get alternate items starting with the first|find the elements at even indices in a list|take every other value of an array starting at zero|select even indexed entries in a tuple
data[1::2]|get alternate items starting with the second|find the elements at odd indices in a list|take every other value of an array starting at one|select odd indexed entries in a tuple
data[1:] + data[:1]|rotate a list left by one|move the first element of a tuple to the end|left shift the array by one with wraparound|put the first entry last
data[-1:] + data[:-1]|rotate a list right by one|move the last element of a tuple to the beginning|right shift the array once with wraparound|put the last entry first
data[-1:] + data[1:-1] + data[:1] if len(data) > 1 else data[:]|swap first and last list elements|interchange the first and last values of a tuple|exchange the two ends of an array|switch the first and last entries in a list
sorted(data)|sort a list in ascending order|arrange the array in increasing order|sort numbers from smallest to largest|return a sorted list
sorted(data, reverse=True)|sort a list in descending order|arrange the array in decreasing order|sort numbers from largest to smallest|reverse sort a list
sorted(data, key=abs)|sort list by absolute value|order the array by magnitude|arrange numbers in increasing order of their absolute values|sort integers ignoring their signs
sorted(data, key=len)|sort strings by length|arrange a list of lists in order of increasing size|order the words from shortest to longest|sort tuples by their lengths
sorted(data, key=len, reverse=True)|sort strings by decreasing length|arrange lists from longest to shortest|order the words by length descending|sort tuples in descending order of size
sorted(data, key=lambda x: x[1])|sort a list of tuples by the second item|order pairs by their second element|arrange rows by second column|sort records using index one
sorted(data, key=lambda x: x[-1])|sort a list of tuples by the last item|order records by the last element|arrange rows by final column|sort nested lists according to their last values
sorted(data) == list(data)|check whether a list is sorted|is the array in nondecreasing order|test if numbers are in ascending order|verify a sequence is sorted low to high
all(x < y for x, y in zip(data, data[1:]))|test if a list is strictly increasing|check that each element is larger than its predecessor|is the sequence strictly ascending|are all adjacent values in strictly increasing order
all(x > y for x, y in zip(data, data[1:]))|test if a list is strictly decreasing|check that each element is smaller than its predecessor|is the sequence strictly descending|are all adjacent values in strictly decreasing order
data == data[::-1]|check if a list is a palindrome|test whether a tuple is palindromic|is the array identical when reversed|does this sequence read the same backwards
len(set(data)) == len(data)|check if all values in a list are unique|does this array have no duplicates|test if a tuple contains only distinct elements|are the list elements all different
len(set(data)) != len(data)|check whether an array contains duplicates|are there repeated elements in the list|test for duplicate entries in a tuple|does any value appear more than once
len(set(data)) <= 1|check whether all list elements are equal|are all items in a tuple the same|test if every value of the array is identical|find out whether the sequence is constant
not data|check if a list is empty|is this tuple empty|test for an empty array|does the sequence contain no entries
list(dict.fromkeys(data))|remove duplicates from a list preserving order|deduplicate an array|return distinct elements in order of first appearance|make list elements unique without sorting
sorted(set(data))|sort unique elements in a list|return the distinct values in ascending order|remove duplicates then sort the array|get a sorted list of unique entries
[x for x in data if data.count(x) == 1]|get elements occurring only once in a list|return non repeating elements of the array|filter out all repeated values|find items with frequency one
list(dict.fromkeys(x for x in data if data.count(x) > 1))|find duplicated values once each in original order|list the repeated elements of an array once each|return distinct duplicate entries in first appearance order|get values appearing more than once without repeating them
{x: data.count(x) for x in data}|count the frequency of each element in a list|create a dictionary of item counts|find occurrences of each value in a tuple|get a histogram of list elements
max(data, key=data.count)|find the most frequent item in a list|get the mode of the array|return the most common tuple element|which value occurs the most
min(data, key=data.count)|find the least frequent item in a list|get the rarest array element|return the least common tuple value|which value occurs the fewest times
next((x for i, x in enumerate(data) if x in data[:i]), None)|find the first repeated value as it repeats|return the first duplicate encountered scanning left to right|get the first element already seen earlier in the list|find the earliest second occurrence in an array
next((x for x in data if data.count(x) == 1), None)|find the first non repeating element|return the first item occurring exactly once|get the earliest unique array entry|first value that appears only once in a list
list(enumerate(data))|enumerate a list|pair each value with its zero based index first|return a list of index value tuples|convert an array into indexed pairs
dict(enumerate(data))|convert a list to a dictionary with indices as keys|map each list index to its element|create a dictionary from a tuple keyed by position|build an index to value mapping
list(data)|convert a tuple to a list|make a shallow copy of a list|copy an array into a new list|turn a sequence into a list
tuple(data)|convert a list to a tuple|turn an array into a tuple|make a tuple from these items|return the list elements as a tuple
dict(data)|convert a list of pairs to a dictionary|turn two element tuples into a mapping|make a dictionary from key value pairs|build a dict using the first item in each pair as key
list(zip(data, data[1:]))|pair consecutive list elements|get adjacent pairs in a sequence|return overlapping pairs of neighbors|zip every element with its successor
list(zip(data[::2], data[1::2]))|split a list into nonoverlapping pairs ignoring leftovers|group the array two at a time into tuples|make pairs of consecutive elements without overlap|pair off even and odd indices
[x for row in data for x in row]|flatten a nested list by one level|merge a list of lists into one list|turn a matrix into a flat list|flatten a list of tuples into a list
tuple(x for row in data for x in row)|flatten nested tuples into one tuple|concatenate a list of tuples as a tuple|convert a matrix to one flat tuple|merge all tuples into a single tuple
[tuple(row) for row in data]|convert nested lists to a list of tuples|turn each row into a tuple|make a tuple from every sublist|convert a list of lists into a list of tuples
[list(row) for row in data]|convert tuples to a list of lists|turn each tuple in a list into a list|make each row a list|convert nested tuples into nested lists
[row for row in data if row]|remove empty lists from a list|discard empty tuples from a list of tuples|filter out empty rows|keep only nonempty sublists
[x for x in data if x is not None]|remove None values from a list|drop null entries in a list|exclude None from the array|keep the elements that are not None
[x for x in data if x]|remove falsy values from a list|keep truthy array elements|discard falsey entries|remove empty or false elements from a sequence
""",
    )
    yield from _rows(
        "data, target",
        """
target in data|check if an element exists in a list|is the target present in a tuple|test list membership|does the array contain a given value
data.count(target)|count occurrences of a given element in a list|find the frequency of a specified item in a tuple|how many times does target occur in the array|count matching entries
data.index(target) if target in data else -1|linear search returning index or minus one|find the first index of an element or -1 if missing|locate a value in an unsorted array returning -1 on failure|search a list for the first position using -1 if absent
[i for i, x in enumerate(data) if x == target]|find all indices of an element in a list|get every position of target in an array|return matching indexes in a tuple|locate all occurrences of a given list item
[x for x in data if x != target]|remove all occurrences of a given value from a list|delete a specified element everywhere in the array|exclude a target item from a list|filter out all entries equal to target
data + [target]|append a value to a list|add an item to the end of an array|place an extra element last in a list|extend the list by a single item
[target] + data|prepend a value to a list|insert an item at the beginning of an array|add a new element at the front of the list|place an extra element first
[(i, j) for i, row in enumerate(data) for j, x in enumerate(row) if x == target]|find all positions of a value in a matrix|list every occurrence of target in a 2d array|return matching row and column pairs in a grid|give every coordinate of a target in a nested list
[(i, j) for i, x in enumerate(data) for j in range(i + 1, len(data)) if x + data[j] == target]|find all index pairs with a given sum|return every pair of indices whose elements add up to target|list the positions of every two sum solution|find all pairs of different indices adding to a given value
""",
    )
    yield from _rows(
        "data, n",
        """
data[:n]|take the first n elements of a list|get a prefix of length n|slice out the first n entries in an array|return the leading n values of a tuple
data[len(data) - min(len(data), n):]|get the last n items of a list|return a suffix of length n|extract the final n entries in an array|take the trailing n values of a tuple
data[n:]|drop the first n elements of a list|skip n initial array entries|cut off a prefix of length n|remove the leading n items in a tuple
data[::n]|slice a list with step n|select every nth element starting at index zero|take elements at indices divisible by n|sample an array at stride n from the start
data[n - 1::n]|select every nth element counting from one|pick elements at positions divisible by n using one based counting|get the nth then the two nth item and so on|take every nth value beginning at position n
data[:n] + data[n+1:]|delete an item at a given index from a list|remove element at zero based index n|exclude the item at index n in a tuple|drop the element at a specified array index
data[n % len(data):] + data[:n % len(data)] if data else data[:]|left rotate a list by n|rotate the array n positions to the left|cyclic left shift a tuple n times|move n elements from the start of a list to its end
data[-n % len(data):] + data[:-n % len(data)] if data else data[:]|right rotate a list by n|rotate the array n positions to the right|cyclic right shift a tuple n times|move n elements from the end of a list to its start
[data[i:i+n] for i in range(0, len(data), n)]|split a list into chunks of size n|group successive elements into blocks of length n|partition an array into sublists of n items|divide a list into smaller lists of a given size
[data[i:i+n] for i in range(len(data) - n + 1)]|produce sliding windows of length n|find all contiguous subarrays of size n|make overlapping list slices of width n|return consecutive windows with stride one
sorted(data)[:n]|get the n smallest elements of a list|find the lowest n values in an array|return the bottom n items in ascending order|extract n smallest numbers
sorted(data, reverse=True)[:n]|get the n largest elements of a list|find the highest n values in an array|return the top n items in descending order|extract n largest numbers
sorted(data)[n-1]|find the nth smallest element of a list|compute the nth order statistic|return the value at rank n in ascending order|find the nth lowest number in an array
sorted(data)[-n]|find the nth largest element of a list|compute the nth greatest item in a tuple|return the value at rank n in descending order|find the nth highest number in an array
[row[n] for row in data]|extract column n from a matrix|get the nth index of each tuple|return the elements of a given column of a 2d array|select the same zero based index from every row
""",
    )
    yield from _rows(
        "data, other",
        """
data + other|concatenate two lists|combine two tuples end to end|join two arrays together|append a second sequence to the first
sorted(data + other)|merge two sorted lists|combine two arrays in sorted order|join and sort two lists of numbers|return both lists merged in ascending order
list(zip(data, other))|zip two lists together|pair corresponding values from two arrays|make a list of tuples from two sequences|combine two lists into elementwise pairs
dict(zip(data, other))|convert two lists to a dictionary|map a list of keys to a list of values|build a dict from two arrays|combine two lists into a key value mapping
[x for pair in zip(data, other) for x in pair]|interleave two equal length lists|alternate items from two arrays of the same size|weave two equal length sequences|merge two equal size lists taking turns
[x for x in data if x in other]|get common elements in two lists preserving repeats from the first|filter the first list by membership in the second|keep items in the first array found in the other|find the intersection of two lists in first list order
[x for x in data if x not in other]|find elements present in the first list but not the second|subtract all occurrences of the second list from the first|return the list difference preserving order|remove from the first array every item in another array
sorted(set(data).union(other))|find the sorted union of two lists|combine and sort unique values in two arrays|merge two lists removing duplicates and sorting|return all distinct elements from two lists in order of magnitude from low to high
sorted(set(data).intersection(other))|find the sorted intersection of two lists|return common distinct elements in ascending order|sort the values shared by two arrays without duplicates|find unique elements common to two lists and sort them
sorted(set(data).symmetric_difference(other))|find the sorted symmetric difference of two lists|sort values present in only one of two arrays|get distinct items exclusive to either sequence in sorted order|sort the noncommon elements of two lists without duplicates
set(data).isdisjoint(other)|check if two lists are disjoint|do these arrays have no common values|test whether two tuples have no elements in common|verify there is no overlap between two lists
not set(data).isdisjoint(other)|check if two lists have a common element|do any values occur in both arrays|test whether two tuples share an item|check for overlap between two lists
set(data).issubset(other)|is the first list a subset of the second|check whether every item in one list belongs to another|test if all elements of the first array occur in the second|check inclusion of the first tuple in the second ignoring repeats
sorted(data) == sorted(other)|check if two arrays are permutations of each other|compare lists ignoring order but keeping counts|test whether two lists contain the same elements with multiplicity|are these tuples equal after sorting
data == other|check two lists for equality in order|are the two arrays identical|test if two tuples match exactly|compare two lists including element order
sum(x * y for x, y in zip(data, other))|compute the dot product of two lists|find the scalar product of two vectors|sum products of corresponding elements of two arrays|calculate the inner product
sum(abs(x - y) for x, y in zip(data, other))|calculate manhattan distance between two vectors|sum absolute differences between corresponding list items|find the L1 distance of two arrays|get taxicab distance between points
sum((x - y)**2 for x, y in zip(data, other))**0.5|calculate Euclidean distance between two vectors|find the straight line distance between two points|compute the L2 distance of two arrays|get square root of sum of squared elementwise differences
[(x, y) for x in data for y in other]|cartesian product of two lists|make all possible pairs taking one value from each array|pair each element of the first list with every element of the second|find all cross pairs of two sequences
[[x + y for x, y in zip(a, b)] for a, b in zip(data, other)]|add two matrices|compute the elementwise sum of two 2d arrays|matrix addition|sum corresponding cells of two grids
[[x - y for x, y in zip(a, b)] for a, b in zip(data, other)]|subtract two matrices|compute the elementwise difference of two 2d arrays|matrix subtraction|subtract the second grid from the first
[[sum(x*y for x, y in zip(row, col)) for col in zip(*other)] for row in data]|multiply two matrices|perform matrix multiplication|compute the matrix product of two 2d arrays|return rows times columns matrix product
""",
    )
    yield from _rows(
        "data",
        """
[list(row) for row in zip(*data)]|transpose a matrix|swap rows and columns in a 2d array|find the transpose of a matrix|turn the columns of a matrix into rows
[list(row) for row in zip(*data[::-1])]|rotate a matrix 90 degrees clockwise|turn a 2d array one quarter turn right|rotate the grid to the right by ninety degrees|clockwise matrix rotation
[list(row) for row in zip(*data)][::-1]|rotate a matrix 90 degrees counterclockwise|turn a 2d array one quarter turn left|rotate the grid anticlockwise by ninety degrees|counterclockwise matrix rotation
[row[::-1] for row in data[::-1]]|rotate a matrix by 180 degrees|turn a 2d array upside down and reverse each row|rotate the grid by half a turn|reverse both axes of a matrix
[data[i][i] for i in range(len(data))]|extract the main diagonal of a square matrix|get the diagonal elements of a matrix|return the primary diagonal in a list|find top left to bottom right diagonal elements
[data[i][-1-i] for i in range(len(data))]|extract the secondary diagonal of a square matrix|get the anti diagonal of a matrix|return the opposite diagonal as a list|find top right to bottom left diagonal elements
sum(data[i][i] for i in range(len(data)))|find the trace of a square matrix|sum diagonal elements of a matrix|calculate the main diagonal sum|add up the primary diagonal entries
sum(data[i][-1-i] for i in range(len(data)))|sum the secondary diagonal of a square matrix|find the anti diagonal sum|add the opposite diagonal elements|total the top right to bottom left diagonal entries
all(row[i] == data[i][j] for j, row in enumerate(data) for i in range(len(data)))|check whether a square matrix is symmetric|test if the matrix equals its transpose|is this matrix symmetric across its main diagonal|verify square matrix symmetry
all(x == int(i == j) for i, row in enumerate(data) for j, x in enumerate(row))|check if a square matrix is the identity|test a square matrix for unit matrix form|is this square array an identity matrix|verify a square matrix has diagonal ones and zeros elsewhere
[len(row) for row in data]|get each row length|return lengths of all tuples in a list|find sizes of the sublists|count items in each nested list
[row[0] for row in data]|extract the first column of a matrix|take the first element from each tuple|return the first item in each sublist|get the first entry of every row
[row[-1] for row in data]|extract the last column of a matrix|take the last element from each tuple|return the last item in each sublist|get the final entry of every row
[row[1] for row in data]|extract the second column of a matrix|take the second element from each tuple|return the second item in each sublist|get the second entry of every row
[(y, x) for x, y in data]|swap values in every pair|reverse each two element tuple in a list|interchange the two items of each tuple|flip all pairs
max(data) - min(data)|find the range of a list of numbers|get the difference between largest and smallest values in a tuple|compute max minus min in an array|find the spread between the extremes of a sequence
sorted(set(data))[-2]|find the second largest distinct number|get the second highest unique value in the list|find the runner up ignoring duplicates|second greatest element in a list of distinct integers
sorted(set(data))[1]|find the second smallest distinct number|get the second lowest unique value in the list|find the next smallest ignoring duplicates|second least element in a list of distinct integers
data.index(max(data))|find the index of the largest element|get the position of the maximum in a list|return the argmax of an array|locate the first maximum value
data.index(min(data))|find the index of the smallest element|get the position of the minimum in a list|return the argmin of an array|locate the first minimum value
(sum((x - sum(data)/len(data))**2 for x in data)/len(data))|compute the population variance of list elements|find variance of the population|calculate mean squared deviation from the average|return population variance of an array
(sum((x - sum(data)/len(data))**2 for x in data)/len(data))**0.5|compute the population standard deviation|find standard deviation of the population|calculate square root of population variance|return population standard deviation of an array
(sorted(data)[len(data)//2] + sorted(data)[(len(data)-1)//2]) / 2|find the median of a list|compute median value of numbers|calculate the median of a tuple|return the middle value of sorted numbers averaging ties at the center
[sum(data[:i+1]) for i in range(len(data))]|calculate the running total of a list|find cumulative sums of array elements|compute prefix sums|return the successive partial sums of numbers
[sum(data[i:]) for i in range(len(data))]|find suffix sums of a list|get reverse running totals in original order|sum from each position to the end of the array|return the sum of every suffix of a tuple
[y - x for x, y in zip(data, data[1:])]|find successive differences in a list|subtract each element from the next|compute first differences of the array|calculate the change between consecutive values
[abs(y - x) for x, y in zip(data, data[1:])]|get the absolute differences of consecutive items|find absolute changes between neighbors|calculate the unsigned difference of every adjacent pair|return absolute differences in a sequence
""",
    )
    yield from _rows(
        "n",
        """
[[int(i == j) for j in range(n)] for i in range(n)]|construct an identity matrix of size n|make an n by n unit matrix|generate a square matrix with ones on the main diagonal and zeros elsewhere|build an identity matrix
[[0] * n for i in range(n)]|make a square zero matrix|generate an n by n array filled with zeros|build a matrix of zeros with n rows and n columns|initialize a square grid of zeros
list(range(1, n+1))|return the numbers from 1 to n|make a list of the first n positive integers|count up from one through n as a list|generate the sequence 1 through n
list(range(n, 0, -1))|count down from n to one as a list|return numbers from n to 1|generate a descending list of the first n positive integers|create a countdown list ending in one
""",
    )


def _procedures():
    search = """def solve(data, target):
    for i, row in enumerate(data):
        for j, x in enumerate(row):
            if x == target:
                return (i, j)
    return None
"""
    for q in [
        "search for a 2d array",
        "search in a 2d array",
        "locate a target in a matrix",
        "search a two dimensional array",
        "find the row and column of an element in a 2d array",
        "find the first position of a value in a nested list",
        "search a matrix for a given value",
        "return the coordinates of an element in a grid or None",
        "2d array search",
    ]:
        yield q, search
    binary = """def solve(data, target):
    low = 0
    high = len(data) - 1
    while low <= high:
        i = (low + high) // 2
        if data[i] == target:
            return i
        if data[i] < target:
            low = i + 1
        else:
            high = i - 1
    return -1
"""
    for q in [
        "binary search a sorted array",
        "binary search",
        "find the index of a value in a sorted list by bisection",
        "search a sorted array in logarithmic time",
        "locate a target in a sorted list returning -1 if absent",
    ]:
        yield q, binary
    running = """def solve(data):
    best = data[0]
    current = data[0]
    for x in data[1:]:
        current = max(x, current + x)
        best = max(best, current)
    return best
"""
    for q in [
        "find the maximum sum of a contiguous subarray",
        "maximum subarray sum",
        "use Kadane's algorithm on a list of integers",
        "find the largest sum among all nonempty consecutive slices",
    ]:
        yield q, running
    indices = """def solve(data, target):
    seen = {}
    for i, x in enumerate(data):
        if target - x in seen:
            return [seen[target - x], i]
        seen[x] = i
    return None
"""
    for q in [
        "two sum",
        "return indices of two numbers adding up to a given target",
        "find a pair of array indices with a specified sum",
        "get positions of two list items whose sum is target",
        "locate two values adding to target and return their indices",
    ]:
        yield q, indices


def _combine():
    # Every operation applies to either a sequence, a nested collection, or
    # a filtered subsequence. Do not require extrema to exist after filtering.
    aggregates = [
        ("sum", "total", "sum({})"),
        ("maximum", "largest value", "max({})"),
        ("minimum", "smallest value", "min({})"),
        ("average", "arithmetic mean", "sum({0}) / len({0})"),
    ]
    for name, alias, pattern in aggregates:
        for noun in ["list", "array", "tuple"]:
            expr = pattern.format("data")
            yield from _rows(
                "data",
                f"{expr}|find the {name} of a {noun}|calculate the {name} of all elements in a {noun}|return the {alias} of a {noun} of numbers|get the {alias} in a given {noun}",
            )
        for noun, src in [
            ("row", "data"),
            ("column", "zip(*data)"),
        ]:
            expr = "[" + pattern.format("row") + " for row in " + src + "]"
            yield from _rows(
                "data",
                f"{expr}|find the {name} of each {noun} in a matrix|compute the {noun} wise {name} of a 2d array|return the {alias} for every {noun}|calculate {name} values along each {noun} in a grid",
            )
            if noun == "row":
                yield from _rows(
                    "data",
                    f"{expr}|find the {name} of every tuple in a list|get the {alias} of each sublist|calculate the {name} in each nested list|compute the {name} of each group",
                )
        for outer, label, wrap in aggregates:
            if outer == "average":
                continue
            expr = wrap.format(pattern.format("row") + " for row in data")
            yield from _rows(
                "data",
                f"{expr}|find the {outer} of the row {name}s in a matrix|compute the {label} among {name}s of sublists|get the {outer} of tuple {name}s in a list|take the {name} of each row then find their {outer}",
            )

    for name, alias, arithmetic in [
        ("add", "sum", "x + y"),
        ("subtract", "difference", "x - y"),
        ("multiply", "product", "x * y"),
        ("divide", "quotient", "x / y"),
    ]:
        for noun, first, last in [("lists", "[", "]"), ("tuples", "tuple(", ")")]:
            expr = first + arithmetic + " for x, y in zip(data, other)" + last
            yield from _rows(
                "data, other",
                f"{expr}|{name} two {noun} elementwise|find the pairwise {alias} of two {noun}|compute the {alias} of corresponding elements in two {noun}|{name} the matching items of two {noun}",
            )

    for verb, alias, expr in [
        ("add", "increase each element by", "x + n"),
        ("subtract", "decrease each element by", "x - n"),
        ("multiply by", "scale each element by", "x * n"),
        ("divide by", "divide each element by", "x / n"),
        ("raise to the power", "raise each element to the power", "x ** n"),
    ]:
        for noun, first, last in [("list", "[", "]"), ("tuple", "tuple(", ")")]:
            code = first + expr + " for x in data" + last
            yield from _rows(
                "data, n",
                f"{code}|{alias} n in a {noun}|{alias} a constant in a {noun}|{alias} a given number in a {noun}|for every item in the {noun} {verb} n",
            )

    filters = [
        ("even", "x % 2 == 0"),
        ("odd", "x % 2 != 0"),
        ("positive", "x > 0"),
        ("negative", "x < 0"),
        ("nonnegative", "x >= 0"),
        ("nonpositive", "x <= 0"),
        ("nonzero", "x != 0"),
    ]
    transforms = [
        ("values", "x"),
        ("squares", "x ** 2"),
        ("cubes", "x ** 3"),
        ("absolute values", "abs(x)"),
        ("doubled values", "2 * x"),
        ("negated values", "-x"),
        ("reciprocals", "1 / x"),
    ]
    for label, test in filters + [("", "")]:
        cond = f" if {test}" if test else ""
        noun = f"{label} numbers" if label else "numbers"
        if test:
            yield from _rows(
                "data",
                f"sum(1 for x in data{cond})|count {noun} in a list|how many {label} entries are in the array|find the number of {label} elements in a tuple|count all {label} integers in a sequence",
            )
            yield from _rows(
                "data",
                f"[x for x in data{cond}]|keep {noun} only|extract the {label} elements of a list|find all {noun} in an array|filter a list to retain {label} integers",
            )
            for pred, quant in [("all", "all"), ("any", "any")]:
                yield from _rows(
                    "data",
                    f"{pred}({test} for x in data)|test whether {quant} numbers are {label}|are {quant} entries in a list {label}|check if {quant} elements in the array are {label}|verify whether {quant} items in a tuple are {label}",
                )
        for term, expr in transforms:
            if term == "reciprocals" and label not in (
                "nonzero",
                "positive",
                "negative",
                "odd",
            ):
                continue
            body = expr + " for x in data" + cond
            subject = f"{term} of the {noun}" if term != "values" else noun
            for command, alternate, left, right in [
                ("return", "list", "[", "]"),
                ("sum", "find the sum of", "sum(", ")"),
                ("sort", "sort in ascending order the", "sorted(", ")"),
                (
                    "sort in descending order",
                    "reverse sort",
                    "sorted((",
                    "), reverse=True)",
                ),
            ]:
                if term == "values" and command == "return":
                    continue
                if term == "values" and not label:
                    continue
                yield from _rows(
                    "data",
                    f"{left}{body}{right}|{command} the {subject} in a list|{alternate} {subject} in an array|{command} {subject}|{alternate} {subject} from a list of integers",
                )
    for comparison, op in [
        ("greater than", ">"),
        ("less than", "<"),
        ("at least", ">="),
        ("at most", "<="),
        ("equal to", "=="),
        ("divisible by", "%"),
    ]:
        test = f"x {op} n" + (" == 0" if op == "%" else "")
        for name, expr in [
            ("count", f"sum(1 for x in data if {test})"),
            ("sum", f"sum(x for x in data if {test})"),
            ("keep", f"[x for x in data if {test}]"),
        ]:
            yield from _rows(
                "data, n",
                f"{expr}|{name} numbers {comparison} n|{name} all elements of a list {comparison} n|{name} the values {comparison} a given number in an array|{name} entries {comparison} a specified value",
            )


def pairs():
    seen = {}
    for source in [_basics, _procedures, _combine]:
        for prompt, code in source():
            if prompt in seen:
                if seen[prompt] != code:
                    raise ValueError(prompt)
                continue
            seen[prompt] = code
            yield prompt, code


if __name__ == "__main__":
    rows = dict(pairs())
    for question, code in rows.items():
        assert question.strip() == question and question
        assert ast.parse(code).body[0].name == "solve"
        compile(code, "<sequence>", "exec")
    print(len(rows), "pairs,", len(set(rows.values())), "programs")
