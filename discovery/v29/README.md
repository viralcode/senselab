# SenseLab 29 · Python studio

**Jijo John** · [jijojohn.me](https://jijojohn.me)

The new neural writer passed 61 of 500 public MBPP tasks using only their descriptions. All 61 correct programs matched training outputs. With one example available to check alternate drafts and simple edits, the system passed 80. Six passes in that condition differed structurally from every training output. All six came from the edit stage.

**Scope.** SenseLab 29 is an experimental short Python writer. Most arbitrary programming questions still fail. It has no repository-wide editing, long-context reasoning or evidence of frontier-model parity. In this study the connected model did not beat a control with peer communication disabled.

## Try it offline

Open **SenseLab29-Studio.html** in a recent desktop browser. The full **SenseLab29.html** also includes the [older modes](../v28/README.md). On phones, use a browser that runs JavaScript and WebAssembly from downloaded files. An attachment preview may not. No model API or inference server is required.

1. Click **Write Python** on the default column task. The writer predicts a function from the question alone. The exact program was excluded from training. Run the example to obtain `[7,2,-1]`.
2. Choose **2D search**, generate, and run. Expect `[1,0]`, the zero-based row and column. Both this search and the while-loop example were training tasks.
3. Choose **Custom score**. Generate a draft, then replace it with the function below. Click **Run test**, open **Teach this correction** and train. Ask the question again, replace the arguments with `[[4,1,8]]` and the expected output with `15`. Test again. Undo restores the earlier local model.

```python
def solve(data):
    return sum(data) + 2
```

The studio runs Python only on request. Check drafts before executing them. **Try other drafts & edits** executes alternatives automatically against the supplied example. It labels the accepted draft's origin. One test can select an incorrect solution. The offline CPython worker restricts imports, builtins, execution time and output. It accepts a function named solve and JSON arguments. This is a limited runner for reviewed exercises. Do not use it for hostile code. Numeric, tuple and dictionary representations can differ across the browser and Linux judges.

## What was trained

* An English feature encoder feeds four groups of 40 hidden units. A learned 4 × 4 matrix shares nonlinear messages between groups and gates adjust the incoming messages for each prompt. Losses propagate across the links as well as through the individual groups.
* A causal decoder combines the shared representation with token position, the previous nine tokens and a running sum of all prefix embeddings. It predicts Python tokens directly. An auxiliary objective predicts the set of tokens used by the program. That head is dropped for inference.
* The exported connected checkpoint contains 910,383 parameters. Its matrices are quantized to int8. The standalone page contains weights, vocabulary, prompt normalization and inference code. It has no function library to select answers from. The writer cannot introduce arbitrary new identifiers outside its 303-token vocabulary. It stops after 110 decoding steps.
* [Data](data29.py) combines original synthetic [sequence](sequences.py), [text](strings.py), [numeric](numbers29.py) and [matrix](transfer.py) exercises with earlier v23 training generators. The builder normalizes functions with the Python AST, caps descriptions per target and deduplicates prompt and code pairs. The final 10,339 pairs cover 2,337 programs. No MBPP or HumanEval files enter this writer's training. Similar tasks can appear in both synthetic exercises and public tests.
* Both models ran for 26 epochs, or 8,239,348 supervised token positions counting repetition. The [control](unlinked.json) omits peer communication in the forward pass while retaining the same layers, seed, optimizer schedule and dataset. Its inactive weights are still exported. This is a one-seed ablation, not a comparison against a large Transformer.

## Execution results

| Task group | Connected first draft | Without peer messages | Connected with one visible test |
| --- | ---: | ---: | ---: |
| MBPP descriptions | 61/500 | 62/500 | 80/500 |
| Separately authored questions | 1/40 | 2/40 | 2/40 |
| HumanEval description adaptation | 12/164 | 12/164 | Not run |
| Withheld matrix combinations | 36/36 | 36/36 | Not run |

[Connected predictions and outcomes](results.json) · [Control outcomes](control.json) · [40 separate questions](fresh.json) · [Evaluation code](benchmark29.py)

The connected model generated 353 exact training matches on MBPP, including all of its passes. There were also 56 syntax errors. The earlier [v28 direct writer](../v28/direct-results.json) passed 1/500. The older [v27 Automatic system](../v27/benchmark.json) passed 51/500. Those systems used different data and architectures. This comparison cannot attribute the change to connected experts. MBPP has been used repeatedly during SenseLab development.

The one-visible-test condition generates a greedy draft and up to four beam candidates, then tries up to 18 generic edits of the greedy draft. The edits include operator substitutions, argument swaps and result conversions. Candidates never receive expected literals in their source. The judge takes the first program passing the first assertion, then runs the entire suite including the remaining assertions. No passing candidate counts as an abstention. On MBPP, 7,829 candidate checks produced 117 selected answers. Of those, 37 failed later checks. The 80 correct answers comprised 61 greedy, 11 alternate neural and eight edited solutions. Of the 80, 72 matched a training string and two more matched a training structure. The six remaining passes are evidence of bounded repair. They do not establish invention of novel algorithms. The page uses the same decoder and edit list with user-entered JSON, and only runs the additional search when requested.

Exact overlap checks compare code strings to this writer's normalized targets. A second check compares Python ASTs after renaming function arguments and locally assigned variables. It preserves literal values, operators and call structure. This is a heuristic. Equivalent algorithms with different syntax can escape it. No connected first draft passed with a new structure on any of the three broader task groups. On the synthetic grid, 36 of 252 combinations are held out by a fixed rule. Each uses familiar clauses and is checked on 12 inputs. All 36 passes had new structures. This measures compositional transfer under familiar phrasing.

The public tests use custom protocols. The MBPP split uses IDs 11–510 from [Google Research](https://github.com/google-research/google-research/tree/master/mbpp), with function name aliasing in the v22 judge. The [HumanEval adaptation](humaneval29.py) extracts descriptions from [OpenAI HumanEval](https://github.com/openai/human-eval), without a function prefix. It strips common example markers heuristically. These are different conditions from standard HumanEval completion. The same restricted Linux judge can reject correct programs. A diagnostic on the official HumanEval solutions passed 132/164, with 30 restricted and two terminated. Treat scores as local regression measurements. The 40 new questions were written separately without consulting the training builders and evaluated after fitting. They are a small internal check.

## Learning a correction

Each verified correction trains a new 303 × 80 output projection by cross-entropy gradients. Its inputs combine the decoder's hidden state and positional features. Similar prompts activate local projections by cosine similarity, with high-confidence matches also adjusting the decoder's plan toward the learned prompt representation. Corrections can conflict. A change is rejected if it fails to reproduce the edited code or changes any previously taught prompt's answer. Up to eight lessons can be saved per browser. They store prompt text, a representation of that prompt, and learned weights. The inference path has no stored corrected program to return. No changes are sent to other devices. Clear lessons to remove local updates.

In the [eight-lesson development check](learning.json), all eight newly specified conventions were reproduced after sequential training. Six were reproduced under rewordings, up from [two before adjusting the matching rule](initial-learning.json). The change was developed on those eight tasks. All 40 separate questions retained their previous outputs. This measures exact reproduction, not independent discovery of the supplied code or a guarantee against forgetting. Each lesson uses multiple gradient passes over one correction.

## Research context

[AlphaCode](https://storage.googleapis.com/deepmind-media/AlphaCode/competition_level_code_generation_with_alphacode.pdf) motivates filtering proposals on visible examples. [GraphAHA](https://arxiv.org/abs/2609.12757) studies adaptive program search and shared states. Here duplicate drafts are skipped and the search budget is small and fixed. [EvalPlus](https://arxiv.org/abs/2305.01210) motivates retaining independent checks after the first passing example. SenseLab uses its own tests and the base public assertions, not the EvalPlus suite. [DeepSeek-V3](https://arxiv.org/abs/2412.19437) provides scale context. No third-party model weights were used.

## Reproduce

Keep discovery/v21 through discovery/v29 together. Use Python 3.12, Node 24 and a disposable Linux environment with libseccomp. Training and evaluation commands can overwrite local checkpoints and reports. Use a clean working copy. Test access rules and timeouts can affect results across machines.

```sh
cd discovery/v29
python -m pip install numpy==2.3.5 torch==2.6.0 playwright==1.62.0 scikit-learn==1.8.0
python -m unittest -v test29.py
python runtime29.py 'take the first column then exclude zeros then sort in descending order'
python train29.py writer29 --threads 3 --epochs 26
python train29.py unlinked --threads 2 --epochs 26 --dense
mkdir -p ../work/v29
curl -fsSL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o ../work/v29/mbpp.jsonl
curl -fsSL https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz -o ../work/v29/humaneval.jsonl.gz
python benchmark29.py writer29 ../work/v29/mbpp.jsonl ../work/v29/humaneval.jsonl.gz results.json --assisted
python benchmark29.py unlinked ../work/v29/mbpp.jsonl ../work/v29/humaneval.jsonl.gz control.json
python -c 'from runtime29 import *; print(json.dumps(load(ROOT/"writer29")))' | node learning.cjs
npm --prefix ../v22 ci --ignore-scripts
python build29.py dist
python -m playwright install chromium
python browser29.py dist/SenseLab29-Studio.html
python browser29.py dist/SenseLab29.html
```

Set CHROMIUM to an existing executable if necessary. The build can take `--base /path/to/SenseLab28.html` to reuse an existing v28 page. Pyodide 314.0.8 is read from ../work/v29/pyodide-314.0.8.tgz or fetched from npm, and checked against its pinned SHA-256 digest. The worker packages the two JS entry points together for offline use. See [runtime notices](PYTHON-NOTICES.txt) and [build source](runner29.py).
