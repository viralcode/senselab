# SenseLab 18 evaluation

The clearest remaining failure is choosing an operation from English. For example, 30 chocolates with 7 eaten became 30 + 7. The digit network and checker agreed on 37 even though the question required subtraction.

## Fresh wording after training

These 24 hand-written prompts were added after the last router fit. They cover familiar tasks. Six of the math prompts deliberately test packing versus sharing, so this small set cannot establish broad accuracy. [Prompts](fresh.json) · [All predictions](fresh_results.json)

| Task | Correct | Wrong | Declined |
| --- | ---: | ---: | ---: |
| Math, exact answer | 9 | 3 | 0 |
| Python, ordered lesson IDs | 10 | 0 | 2 |

All six packing and sharing cases passed. Two percentage problems failed in addition to the chocolate example. A savings rate of 25% became 1344/25, and a discounted price of 66 became 3. The Python router declined a palindrome request with punctuation and a request for a sorted copy. Python scoring checks the selected lesson sequence. A matching ID alone cannot establish that the code satisfies every constraint in the request.

## Controlled tests

| Check | Passed | Interpretation |
| --- | ---: | --- |
| Single columns | 1,300 / 1,300 | Complete training table including carries and borrows |
| Integer expressions | 4,500 / 4,500 | 1,500 seeded operand pairs with 2 to 24 digits, each added, subtracted and multiplied |
| Linear equations | 600 / 600 | Generated equations with known integer solutions |
| Compound expressions | 600 / 600 | Generated inputs with a fixed expression structure |
| Greedy code reconstruction | 85 / 85 | Exact match to the normalized training functions |
| Python examples | 85 / 85 | One executed call per reconstructed function |
| Additional Python checks | 1,141 / 1,141 | Sorting, search, two-sum and primality |
| Three-step Python programs | 396 / 396 | Each passed 32 list inputs, totaling 12,672 matching outputs |

[Report](report.json) · [Node inference](bench.js) · [Python verification](test.py)

The digit network trained on 200 addition, 200 subtraction and 900 multiplication cases. Longer arithmetic uses repeated predictions and fixed control flow. The comparison against BigInt fails closed. Division and algebra rely on symbolic logic. The code decoder trained on 4,378 next-token targets including end markers, with 290 vocabulary entries and 83 optimizer updates. The program tests cover 12 choices of first operation, 11 different second operations and three summaries. Training contained individual functions. The test uses familiar phrases and a deterministic wrapper. A separate Python implementation computes the expected outputs on the same 32 lists, including empty lists, duplicates and negative numbers. These are correlated tests of composition, not 12,672 independent coding tasks.

## Development history

The [first run](initial.json) got 19/20 math and 19/20 Python development prompts right. A browser check exposed a different error. The question about 8 pens in each of 13 boxes produced 8/13. Additional wording for grouping, sharing and Python aliases was added before retraining. That regression case now returns 104. The [development set](questions.json) then scored 20/20 math and 19/20 Python. These examples informed development.

The final router training set comprised 44,100 generated arithmetic prompts and 4,689 Python prompts. Masking digits and normalizing wording reduced them to 9,073 and 700 distinct feature sequences respectively. These counts describe template expansion. They do not measure human-written diversity. The experiment uses one training run per configuration, without an external benchmark or a matched model with peer links removed.
