# SenseLab 20 · Python writer

**Jijo John** · [jijojohn.me](https://jijojohn.me)

The default browser model writes a function one token at a time. It takes a natural-language request and has no lesson IDs, retrieval database, search over stored programs or compiler to fill in missing code. This release focuses on generation. The earlier [math and loop-discovery experiments](../v19/README.md) remain separate.

## Try the model

Open `SenseLab20.html` and press **Write Python**. The initial prompt asks for a search of a 2D array. With the shipped weights it generates the following code.

```python
def search(data, target):
    for i, row in enumerate(data):
        for j, x in enumerate(row):
            if x == target:
                return (i, j)
    return None
```

For example, `search([[8, 3], [], [2, 7, 3]], 7)` returns `(2, 1)`. Coordinates start at zero. The first match wins, rows can have different lengths and the function returns `None` for a missing value.

Try changing the prompt to “count negative numbers in a 3D array” or “find all positions of even numbers in a list”. Inspect the token trace and download the generated Python for review. The browser never executes Python.

## What was trained

The [data generator](corpus.py) produces synthetic source with a fixed family of Python loops. It combines input depth, operation and predicate. Nine combinations were excluded before training. The rest produced 249 unique target functions and 15,936 training pairs, including repeated wording. Synthetic source templates are used for training and testing only.

[train.py](train.py) trains 267,766 parameters from scratch for 20 epochs on CPU. Word and adjacent-word embeddings feed four 24-dimensional groups with a shared neural transform and a learned matrix of connection strengths. Gradients flow jointly through the groups and the token predictor. The groups share parameters across experiences. There is no claim that these connections improve accuracy over a baseline.

[writer.js](writer.js) consumes the learned prompt vector and eight previous token embeddings to predict the next of 54 vocabulary entries. Generation starts from an empty buffer and uses its own predictions until the end marker. This includes function names, parentheses, loop bodies and whitespace. [app.js](app.js) checks prompt scope and adds warnings to the output. These checks do not write, retrieve, repair or replace functions. The model can emit syntactically invalid or semantically wrong code. A high token probability does not guarantee a correct answer.

## Evaluation

[All 54 prompts and outputs](results.json) · [Test harness](test.py) · [Training history](loss.json)

| Measure | Observed |
| --- | ---: |
| Exact target source on six phrasings of each of nine withheld combinations | 46/54 |
| Compiled as Python | 53/54 |
| Withheld functions generated exactly at least once | 9/9 |
| Checks on those nine distinct exact outputs | 1,152/1,152 |

The eight mismatches are included in the report. For instance, “find a target in a matrix” returned matching values instead of a position. All 54 browser outputs were compared with the Node decoder. The execution checks cover 128 inputs per distinct exact program. Only reviewed exact matches were run. The other completions were scored by text match and syntax. The array-search prompt was a known design target. These are hand-written internal tests of recombination within the training grammar. They do not establish general programming ability or algorithm invention.

## Optional broader model

Select **Qwen Coder** to use a separate pretrained model locally. The page links to [Qwen2.5-Coder 1.5B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF). Download the 1,117,320,768-byte GGUF file and choose it in the file picker. The page checks size and header only. The tested file has SHA-256 `cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046`. Use the official source. The model is not bundled. Loading is local and must be repeated after closing the page. Desktop Chrome is recommended. Long completions can take minutes on a CPU. The optional path was smoke-tested in Chromium with a short arithmetic function. It did not contribute to the SenseLab results above.

## Build and reproduce

Use Python 3.12 and Node 24. The ZIP contains the ready-to-open page. From the project root, the following commands build it from the exported weights and run the evaluation.

```sh
cd discovery/v20
npm ci --ignore-scripts
python build.py ../dist
python test.py
python -m pip install playwright
python -m playwright install chromium
python browser_test.py ../dist/SenseLab20.html
```

An optional second argument to `browser_test.py` is the local GGUF path. The browser check runs offline. The builder embeds the MIT-licensed wllama 2.3.7 runtime and a single-thread WebAssembly binary. It switches to a classic worker and uses a data URL to support local file tabs. License notices are included in the page.

To retrain, use a separate checkout. Run `python -m pip install torch==2.6.0 numpy==2.3.5`, then `python train.py` from this directory before rebuilding. The fit overwrites `writer.json` and `loss.json`. Floating point differences can change exact generations. The test harness writes `results.json` and the browser test expects those results to match the exported weights.
