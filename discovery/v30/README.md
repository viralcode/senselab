# SenseLab 30 · Offline Chat and Python Studio

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab can hold a short conversation, answer questions about notes you provide, and write and test short Python functions on your device. It can also infer a program from examples, ask for another input when the examples are ambiguous, remember a tested solution and reuse parts of it in a new task. The page contains the weights, search algorithms, interpreter and documentation index. It runs offline with no model API.

This release extends the [v29 writer](https://github.com/viralcode/senselab/blob/56e47103dd72d5ed45fb0a061cf364457c248355/discovery/v29/README.md) and [previous v30 build](https://github.com/viralcode/senselab/tree/56e47103dd72d5ed45fb0a061cf364457c248355/discovery/v30). The non-Transformer Python writer has **1,421,083 parameters** including a recurrent translator. Chat and two readers add **738,470**, bringing the combined total to **2,159,553** before local lessons. Its best results are on short, familiar operations. It passed **41 of 369** eligible public problems in the additional [MBPP check](program_public.json). General-purpose programming, broad English comprehension and autonomous application development remain open.

## Try the studio

Open **SenseLab30-Studio.html** from the release bundle in a recent desktop browser. To build it from the repository, use Python 3.12+ and Node 24+.

```sh
python3 discovery/v30/build.py
```

Open `discovery/v30/dist/SenseLab30-Studio.html`. The first build downloads the pinned Pyodide runtime from npm unless the archive is available in `discovery/work/v29/`. The builder checks the SHA-256 digest and embeds the runtime and licenses. No training dependencies are required for inference.

### Test generation without retrieval

Choose **Filtered rank** to select **Neural translation · raw**. Select **Write Python** and **Run test**. For `[360,360,315,180,90,0,-90]`, the second largest distinct number that is even and divisible by 45 is **180**. The result line compares the draft against 12,095 training programs, both verbatim and with numbers masked. Changing even a few tokens can produce a different string with the same behavior.

Try **Odd squares** or send `Neural Python: Sum the squares of positive odd numbers` in Chat. On `[-3,0,2,3,5]`, expect **34**. Raw mode disables retrieval, rank rules and repair. It may decline a request or output invalid code. Automatic mode can use the earlier writer, a saved solution, rule-based checks and the new translator. The label above the draft identifies the chosen route.

**What changed.** The [legacy byte audit](byte_audit.json) found exact training replays for all 52 key vectors. Its rank adapter uses English rules to select one of eight learned bodies. The new [translation model](program.js) learns to generate Python tokens and copy numbers with a recurrent network trained from scratch. The [training generator](program_data.py) still supplies a limited grammar for lists, ranks and arithmetic.

| Test of the raw translator | Passed | Passes with an unseen program structure |
| --- | ---: | ---: |
| Generated prompts with held-out reference structures | 360/360 | 360 |
| Extra nesting or filters | 56/120 | 45 |
| Fresh hand-written prompts | 16/24 | 3 |

These are [execution tests](program_results.json) with 30 inputs per prompt. Structures ignore numeric values and variable names. The structured set shares a grammar with training. On the [public MBPP subsets](program_public.json) the raw model passed three output checks out of 770 and missed the requested sorting algorithm in all three. Automatic mode had no overall gain. See [training overlap, limitations and failures](RESEARCH.md#replay-or-composition).

### Have a conversation

Select **Chat** in the top bar or add `#chat` to the page address. Press Enter to send and Shift + Enter to start another line. The single HTML file contains SenseLab’s own weights. There is no model service, account or network request for chat.

| First message | Follow-up | What to look for |
| --- | --- | --- |
| How does a neural network learn? | Give me an example | A handwritten digit example. Try “Go deeper” next. |
| Remember that my project is called Atlas. | What's my project called? | The name Atlas, even after switching tabs within Studio |
| Notes: Zarina designed the lighthouse in Wellington on Friday. | Who designed the lighthouse? | Zarina. Ask “Where?” and “When?” and check **Source sentence**. |
| What is 23 times 5? | Divide that by 5 | 23. Expand **Show calculation** to see the operation. |
| Find the second largest unique number without sorting | Give me an example | A Python draft and a sample input. Select **Open in Python studio** to test it. |

For a question in the same message, try `Notes: The prototype powered 24 sensors for twelve hours. How many sensors did the prototype power?` Expand **Source sentence** to verify the answer.

**Add notes** loads a text or Markdown file into the composer for review. Press **Send** to include it. Pasted notes can start with `Notes:`. The message limit is 12,000 characters including the prefix. The reader accepts up to 180 sentences per passage. Request a summary to see selected sentences.

**New chat** and reloading clear the chat, including names, pasted text and recent messages. The page keeps up to 48 exchanges in memory and has separate limits for facts and text. Python lessons and saved programs use their existing storage. Opening a Python draft from chat leaves execution up to you.

**How far it goes.** The small recurrent decoder learned short responses across 90 subjects and a set of conversational exchanges. It often repeats learned wording. It can misunderstand a question, miss a reference to an earlier turn or give a general definition when you need a specific fact. It has no live web access. Arithmetic, short writing patterns and note retrieval use additional local logic. Free-form conversation on arbitrary subjects remains an open goal.

In [additional checks](chat_report.json) it chose the intended topic for **18/20** questions about familiar subjects. It missed questions about computer instructions and debugging. It extracted **11/12** exact answers from short notes and quoted the full sentence for a departure time. On [longer public paragraphs](passage_results.json), Chat extracted only 23 exact answers for 300 answerable questions and offered 19 spans on 300 unanswerable questions. See [SQuAD attribution and evaluation](RESEARCH.md#reading-unfamiliar-notes). The topic score checks routing only. See the [evaluation details](RESEARCH.md#conversation-and-reading) for the separate development and replay tests.

### Find a ranked number without sorting

Choose **Distinct rank**, then **Write Python** and **Run test**. You can also type `Find the second largest unique number without sorting`. On `[[9,9,4,7,7,-1]]` the answer is `7`. The function keeps the best two distinct values in one pass with constant extra space. With fewer than two distinct numbers it returns Python `None`, shown as JSON `null`.

| Try this request | Arguments | Expected |
| --- | --- | --- |
| Second largest distinct number without sorting | `[[-8,-2,-2,-3]]` | `-3` |
| Second largest including duplicates | `[[9,9,7]]` | `9` |
| Third smallest distinct number | `[[5,1,2,2,4]]` | `4` |
| Find the kth greatest distinct value | `[[9,4,9,7],2]` | `7` |

In Automatic mode, simple rank requests can use hand-written checks after a neural draft. Legacy byte mode uses those rules to determine the program. Here “unique” means rank distinct values. Each number counts once even if it occurs repeatedly. Say “including duplicates” to rank occurrences. Studio returns the selected value. The Studio displays its interpretation, supplies an example if your test fields are blank, and checks five additional inputs for a standalone rank request. It rejects `sorted` and `.sort` in edits when the prompt prohibits sorting. That check cannot recognize every hand-coded sorting algorithm. See [implementation and constraints](RESEARCH.md#rank-selection).

### Teach a new operation

1. Expand **Learn a function from examples** and choose **List pipeline**. Select **Generate and check function**. Studio infers a chain that takes absolute values, removes duplicates and sorts the results. It uses the first three pairs for search and reserves the fourth for a separate check.
2. Select **Remember tested solution**. Reload this page in the same browser. The solution should appear in **Verified library** if the browser allows persistent storage.
3. Enter `Sort distinct magnitudes then sum the list`. Choose **Write Python**. Use `[[-5,5,1,2]]` as arguments and `8` as the expected result. Select **Run test**. Both signs of five contribute a single five.
4. Use **Forget** to remove the solution. For automatic saving during the current session, enable **Automatically remember**. This requires three distinct public inputs with expected outputs and a passing separate check.

### Watch an ambiguous task fail and recover

Enter a description and these lines under **Learn a function from examples**.

```jsonl
[[0],0]
[[1],1]
[[2],2]
```

Choose **Generate and check function**. The identity function and absolute value agree on every supplied pair. Studio can find a disagreement at `[-1]`. Enter `1` and choose **Check this input**. The first draft fails, so the writer blocks learning it. Choose **Use failed check as an example and retry**. Once search sees that answer, enter a new pair such as `[[-8],8]` under **Independent check**. Passing a few examples cannot establish correctness for all inputs.

### Write and run Python

- Try **Word counts** or **Nested lists**, then **Write Python** and **Run test**. For composition, ask `flatten nested lists recursively then sum the list`. Use `[[[3],2,[[6,-4]]]]` and expect `7`. The recursive call stays inside its own step. The experimental byte decoder is available under **Writer**.
- Choose **Bounded loop**. The request `write a loop that terminates at 10, loop should print 1 - 10` produces `for i in range(1, 11):` with an indented `print(i)`. The Studio checks stdout against its interpretation. Change `11` to `10`, select **Check output**, then **Repair loop**. Check the displayed bounds too. A mistaken interpretation can pass its own output check.
- Choose **Reason about order**. The prompt asks for a sum after squaring after filtering. For `[-3,2,4,0]` the result is `20`. Squaring first would give `29`. Use one connector throughout a chain of 2–24 short steps. Try “then”, “before”, “after”, “followed by” or “preceded by”. Some functions have incompatible input or output types.
- Try **Print text** or `write a program to print hello world`. Check the selected text before running. Use quotes for ambiguous messages. **Open website** produces a downloadable `webbrowser.open("https://www.google.com/")` script. Desktop actions require desktop Python. The page never launches those actions itself.
- Choose **Transfer** with or without the two starter lessons. For a custom lesson, choose **Custom score**, edit the return statement to `return sum(data) + 2`, run the test and choose **Teach this correction**. Original adapters support undo and individual removal. **Start with a blank function** lets you edit a solution when the writer cannot generate one.

### Explore APIs and export a result

Open **Explore a Python file or library**. Select **Search the standard library** and search for `square root`. Review the suggested function and select **Draft API call**. The local index covers 227 functions from 20 Python modules. These suggestions use required positional arguments. Optional parameters, imports and environment setup may need changes.

You can also load one UTF-8 `.py` or `.pyi` file up to 512 KiB with 1–2,000 public top-level functions. Studio parses definitions and docstrings without importing the file. Select a simple positional function and use **Save copy with tested replacement** after testing a `solve` function with matching arity. Studio compiles a separate copy for syntax. Check the diff and run your project tests. Decorators, complex signatures and inline bodies are outside the replacement tool's scope.

Save a function as Python, a callable `Solution` class, or a JSON command-line program that reads an argument array from stdin. Discovered list and text pipelines can also export a JavaScript function. The JavaScript emitter covers the supported small integer and ASCII domains. Arbitrary Python translation, full applications and repository-wide edits remain unsupported.

**Review all code before running it.** The local runner limits time, imports and output. Use trusted exercises. **Try other drafts & edits** executes generated alternatives against your examples. The runner is unsuitable for hostile code. The browser stores prompts, program text or operation identifiers and learned weights when you save. Test cases stay in the active page. Avoid sensitive data.

## Measured results

These historical comparisons predate the recurrent translator. They compare the previous v30 writer with the byte and rank update, without saved lessons. First drafts receive only the request. The [research notes](RESEARCH.md) describe the training budget, routing changes, independent checks, search costs, parameter efficiency and remaining limitations.

| First draft | Prior v30 | Byte and rank update |
| --- | ---: | ---: |
| [Reworded descriptions of known functions](learning_report.json) | 3/20 | 16/20 |
| [Earlier unfamiliar list wording](reasoning.json) | 37/96 | 75/96 |
| [Additional unfamiliar list wording](learning_report.json) | 12/96 | 22/96 |
| [Reversed familiar instructions](reasoning.json) | 96/96 | 96/96 |
| [Public MBPP, eligible IDs in 11–510](public_report.json) | 43/401 | 45/401 |
| [Public MBPP, eligible IDs in 511–974](public_report.json) | 36/369 | 41/369 |

The internal questions describe known tasks. We inspected these sets during development and adjusted routing. The first public subset also informed a confidence threshold. We ran the additional public subset afterward. It gained seven passes and lost two against the earlier baseline. The rank update added one pass on this subset. The public evaluator uses only tasks expressible through literal JSON test pairs. Its scores cannot be compared directly to the v29 Linux benchmark. See the [evaluation protocol](RESEARCH.md#public-problems) for the exclusions and failure modes.

In [example-driven search](discovery_report.json), Studio found programs for **16/16** author-designed tasks. Each received three examples and passed four more inputs. On six related transfer tasks both configurations passed **6/6**. Reusing previous pipelines reduced total search expansions from **62,612 to 432**. This measures search effort on related tasks, with the cost of learning the original pipelines excluded.

### Earlier regression suites

Each workflow must return the expected type and value for six inputs. The writer receives no test values or repair attempts. The starter lessons were chosen after seeing development failures and are off by default.

| Task set | v29 | v30 without lessons | v30 with two corrections |
| --- | ---: | ---: | ---: |
| [Development workflows](workflows.json) | 3/96 | 96/96 | 96/96 |
| [Different combinations](transfer.json) | 8/96 | 96/96 | 96/96 |
| [Reworded development workflows](holdout.json) | 7/96 | 96/96 | 96/96 |
| [Previously inspected challenge](challenge.json) | 5/96 | 96/96 | 96/96 |
| [Matrix tasks, exact source match](holdout.json) | 36/36 | 36/36 | 36/36 |

The first two sets of 96 use a small vocabulary of 12 list operations and six outputs. Some programs behave identically. The second set excludes development prompts. Neither set has been audited for overlap with v29 training. Rewordings reuse the task semantics. The [matrix check](../v29/transfer.py) compares generated source to the canonical program. The previous challenge was inspected during development and related phrases were added. Treat these results as regression checks.

[Correction checks](lessons.json) measured exact recall on two sets of rewordings. Scores rose from 13/16 and 6/8 in v29 to 16/16 and 8/8. For similar requests with different requirements, teaching changed 3/16 and 2/8 outputs in v29 and 0/16 and 0/8 in v30. Unchanged answers can still be wrong.

The [desktop checks](api_checks.py) cover 15 scripts, four requests to print messages and 20 expected refusals with and without starter lessons. Mocked imports check call order and arguments. The [numeric checks](constraint_checks.py) cover 120 range cases with both code generation strategies, 10 rejections and eight synthesized arithmetic functions. These tests include known failures and training-like requests.

## Reproduce

Use a disposable environment on macOS or Linux with the supplied checkpoints. The evaluation scripts run generated functions locally and rewrite their JSON reports. The browser test uses Playwright and Chrome in a temporary offline profile.

```sh
cd discovery/v30
python3 checks.py
python3 audit_bytes.py
python3 program_checks.py --save program_results.json
python3 chat_checks.py
python3 api_checks.py
python3 constraint_checks.py
python3 selection_checks.py
python3 evaluate.py
python3 holdout.py
python3 challenge.py
python3 reasoning_eval.py
python3 learning_eval.py
python3 discovery_checks.py
python3 build.py
# Optional with Playwright installed for Node and Chrome available
node studio_check.cjs dist/SenseLab30-Studio.html
node chat_check.cjs dist/SenseLab30-Studio.html
# Optional with a local copy of the original MBPP JSONL
python3 public_eval.py /path/to/mbpp.jsonl
python3 public_eval.py /path/to/mbpp.jsonl --translation
# Optional. Downloads the public SQuAD evaluation file on first use.
python3 passage_checks.py --data ../work/qa --save passage_results.json
```

[checks.py](checks.py) tests 17 original adapters, 48 restored verified solutions, 40 previous outputs, ordering through 24 clauses, API selection, ambiguity checks and JavaScript export. [studio_check.cjs](studio_check.cjs) covers actual offline Python execution, correction, reload, reuse, downloads and file replacement.

### Retrain the two new components

The published runs used Python 3.12 and PyTorch 2.8 on CUDA. CPU training is available with `--device cpu`. Run the following in `discovery/v30` with NumPy and PyTorch installed. The reader downloads a digest-checked copy of the public SQuAD training file. The translator generates its data locally. The two smaller checkpoints are comparison runs. Exact optimization results can vary across platforms.

```sh
python3 train_program.py --count 4096 --out ../work/small
python3 train_program.py --out ../work/base
python3 train_program.py --variation 8192 --epochs 18 --out ../work/varied
python3 program_checks.py --weights ../work/varied/program.json
python3 train_passage.py --data ../work/qa --out ../work/reader
python3 passage_checks.py --data ../work/qa --calibrate
```

To deploy a retrained pair, back up the existing files. Copy `program.json` and `program_fit.json` from the varied run. Copy `passage.json` and rename its matching `trials.json` to `passage_trials.json`. Rebuild the page and rerun the checks against the new files. The build verifies both checkpoint digests and the translator corpus fingerprint.

For the earlier layers use Python 3.11.13 with PyTorch 2.6.0 and NumPy 2.2.6 in a separate environment. In `discovery/v30`, run `python train_bytes.py` for the shared weights, then `python train_selection.py` for the rank adapter, `python train_dialogue.py` for conversation, `python train_reader.py` for span extraction and `python index_stdlib.py` for the compressed standard-library index. Run `python sample_efficiency.py` for the three-budget, three-seed experiment and `python capacity_eval.py` to compare the three model sizes. Both refit into temporary directories. Installed CPython documentation and numerical libraries can affect the results. Run `python train_instruction.py`, `python train_api.py`, `python train_semantic.py` and `python train_binding.py` only to refit the earlier layers. Back up checkpoints before refitting and rebuild the page afterward.
