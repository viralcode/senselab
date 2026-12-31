# SenseLab 19 · Discover a rule

**Jijo John** · [jijojohn.me](https://jijojohn.me) · [Tests and failures](RESULTS.md)

Show the browser a few input lists and their expected integer outputs. It searches for a loop, shows the Python implementation and asks a follow-up question when it finds competing explanations. You can test a new list, trace every step, switch ranking methods and download the Python with assertions. All inference is local.

## Start

From the repository root, use Python 3.12 to build the offline file. The builder only needs the standard library. The ZIP already includes the built page.

```sh
python discovery/v19/build.py SenseLab19.html
```

Open `SenseLab19.html` in a browser that supports JavaScript, BigInt and gzip DecompressionStream. Select **Find a rule** with the starter examples. For the largest sum of a contiguous part of a list, the answer for `[1,-2,3]` is 3. Confirm it, then test `[5,-1,5]`. Inspect the trace to see how the proposed loop arrives at 9.

For a custom task, paste 2 to 16 different examples with one pair per line. Lists can contain up to 20 integers between −100 and 100. Use `=`, `→` or `->`. The outputs and running states are bounded by ±10¹². For example, try the following before deciding what should happen for a negative value.

```text
[2,3] = 5
[4,2,1] = 7
[5,3,1,2] = 11
```

## How the solver works

1. [grammar.js](grammar.js) creates 63,163 distinct expression trees with up to three operations from state, current value, previous value, position, zero and one. Operations include arithmetic, min, max, absolute value, square and two conditional resets. Each expression can return either the last state or the peak starting at zero. This gives 126,326 candidate programs, including many with identical behavior.
2. [train_search.py](train_search.py) trains a 7,376-parameter neural model on sets of input/output examples. A shared encoder combines each example with the other examples' mean activation. A learned matrix couples the 16 operator and terminal predictions. The combined loss backpropagates through both paths. This version uses shared weights for new examples. The earlier individual adapters remain in the separate Python lesson decoder.
3. [discover.js](discover.js) checks all candidates against the examples. Among exact matches it rewards likely ingredients using clipped neural scores and penalizes length. **Simplest first** ignores neural scores. Neither mode sees the task name, lesson programs or test outputs. The browser interprets a fixed set of numeric operations. It never runs the text it exports.
4. When two fitting rules disagree on a small probe, the app asks which result you intend. Any supplied answer becomes another constraint and the neural scores are recomputed. This changes the search in memory. The underlying weights stay fixed. The probe search compares up to 200 alternatives on 56 inputs. A lack of disagreement does not prove uniqueness.
5. The **Math** and **Python** tabs reuse the [version 18 digit and code models](../v18/README.md). The new English models learn from expanded prompts and include a clarification class. Explicit word-order checks can reverse a subtraction or percentage ratio. English coding still selects among known functions. Use Discover to search beyond these functions.

## Reproduce

Tested on CPU with Python 3.12, Node.js 24 and the dependencies below. Run from the project root. The relative imports require the sibling v18 folder. Training overwrites exports, so use a separate checkout to preserve a reference copy.

```sh
python -m pip install torch==2.6.0 numpy==2.3.5 scikit-learn==1.8.0 safetensors==0.8.0
python discovery/v19/tasks.py
python discovery/v19/train_search.py
python discovery/v19/train_language.py
python discovery/v19/build.py SenseLab19.html
```

The following evaluation uses the included weights or your retrained ones. No external dataset downloads are needed. Only the browser test needs Playwright.

```sh
python discovery/v19/tasks.py
python discovery/v19/check.py
node discovery/v19/language_test.js
python -m pip install playwright
python -m playwright install chromium
python discovery/v19/browser_test.py SenseLab19.html
```

The test harness checks the restricted syntax and runs the emitted functions locally. Use trusted project files and keep Python assertions enabled. Generated data go to `discovery/work/v19`. The reports in this folder are rewritten by the checks. Floating-point training may vary across environments.

The Python lesson corpus retains [per-function source credits](../v18/programs.json), [CC BY 4.0](../v18/CC-BY-4.0.txt) and the [Keon MIT notice](../v18/Keon-MIT.txt). The discovery model trains on generated numeric examples.
