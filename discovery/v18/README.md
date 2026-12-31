# SenseLab 18 · Math and Python

**Jijo John** · [jijojohn.me](https://jijojohn.me) · [Evaluation](RESULTS.md)

This experiment adds two specialist tools alongside the SenseLab 17 reading room. The weights run in the browser. Each tool takes English prompts. You can also enter an expression directly or choose a Python function from the menu.

## Try it locally

From the project root, build a single offline page with Python 3.12 using the standard library.

```sh
python discovery/v18/build.py SenseLab18.html
```

Open `SenseLab18.html` in a current browser with JavaScript and gzip DecompressionStream support. The distributed ZIP already contains this page and the previous reading room. The template `index.html` needs the build step.

| Mode | Try | What to inspect |
| --- | --- | --- |
| Math | `3(x + 4) = 39` | The solution is 9. Inspect the substitution and digit trace. |
| Math | `2/3 + 1/6` | The exact result is 5/6. |
| Math | A box contains 8 pens. How many pens in 13 boxes? | Check that the proposed operation is multiplication. |
| Python | Write a Python function for binary search | The search expects a sorted input. |
| Python | Keep even numbers then square them then sum them | For `[4, 2, 3, 4, -1, 6]` the result should be 72. |

Save .py includes an example and the applicable credits. Inspect the downloaded program and test it in a local Python environment. The page itself never executes Python. Some functions assume nonempty inputs, particular types, or bounded sizes. Check those assumptions before use.

## What was learned

* **Arithmetic.** A two-hidden-layer network predicts each result digit and the next carry or borrow. A fixed algorithm orders columns and partial products. JavaScript BigInt checks each computed integer result and rejects mismatches. Sign handling, parsing, fraction reduction, division, limited integer powers and solving a linear equation in x use explicit algorithms. Enter at most 50 characters per numeric literal. The solver limits intermediate sizes.
* **Linked code experiences.** Each lesson owns a 64-dimensional key and a rank-one neural adapter. Three neighbors are selected by TF-IDF similarity over the lesson and code. A learned gate weights each peer's adapter output. Gradients flow through the local and peer adapters during training. A gradient check in `train_code.py` compares connected and detached paths. The exported model caches the mixed vectors for inference. Whether the links improve performance remains untested.
* **Token generation.** A shared 160,865-parameter model including the lesson parameters predicts one token from the mixed vector, position and previous token. During inference it uses its own previous output. This is a small memorization experiment with 85 functions. A fixed builder connects up to five supported steps in the requested order, including an optional final summary. It does not invent new algorithms.
* **English routing.** Two neural classifiers use word, word-pair and prefix features. One proposes one of 13 arithmetic plans. The other maps individual instructions to lesson vectors. Rules segment multi-step prompts and restrict allowed combinations. The menu bypasses classification. Exact arithmetic cannot detect a misread question.

## Data and attribution

[programs.json](programs.json) contains each normalized function, its origin, example arguments and digest. [lessons.json](lessons.json) records the selections and aliases. The training set uses 60 functions adapted from [30 seconds of code](https://github.com/30-seconds/30-seconds-of-python/tree/42680a0cd6f7af5282c1a6f943ffd9fc67238e7e) under [CC BY 4.0](CC-BY-4.0.txt), nine adapted from [Keon](https://github.com/keon/algorithms/tree/5991e05d58daf461ed6a9fc05e47afafc851fd2f) under the [MIT license](Keon-MIT.txt), and 16 SenseLab examples. Keep the relevant attribution and notices with reused code. Changes include selecting functions, removing comments and docstrings, normalizing formatting and adjusting some input conventions and edge cases. See [sources.py](sources.py) for the transformations. [stories.json](stories.json) supplies the math templates.

## Reproduce the run

Tested on CPU with Python 3.12, PyTorch 2.6.0, NumPy 2.3.5, scikit-learn 1.8.0, safetensors 0.8.0 and Node.js 24. Use a fresh environment or separate copy to preserve the shipped exports. Training overwrites model files. Execution order matters because the code router uses the trained lesson vectors.

```sh
python -m pip install torch==2.6.0 numpy==2.3.5 scikit-learn==1.8.0 safetensors==0.8.0
python discovery/v18/train_digits.py
python discovery/v18/train_code.py
python discovery/v18/train_router.py
python discovery/v18/build.py SenseLab18.html
```

Training uses the included corpus. Optional `python discovery/v18/sources.py` rebuilds the corpus from pinned upstream archives and requires network access on first use. The full decoder checkpoint is written to `discovery/work/v18/decoder.safetensors`. The browser needs only the three JSON exports embedded by the builder. Numerical differences across machines may affect training.

Run the following checks with either shipped or newly trained exports. The first two only need Python and Node. The browser test also needs Playwright and Chromium.

```sh
python discovery/v18/test.py
node discovery/v18/fresh.js
python -m pip install playwright
python -m playwright install chromium
python discovery/v18/browser_test.py SenseLab18.html
```

The Python harness verifies a fixed digest of the reviewed source corpus before executing exact matches and bounded wrappers. It is not a sandbox for untrusted programs. The tests rewrite `report.json` and `fresh_results.json`. See [RESULTS.md](RESULTS.md) for the interpretation.
