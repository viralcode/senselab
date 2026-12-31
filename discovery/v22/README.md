# SenseLab 22 · Write and test Python offline

**Jijo John** · [jijojohn.me](https://jijojohn.me)

Open `SenseLab22.html` in a recent desktop Chrome browser. The single file includes the models, parser and a small MicroPython runtime. Prompts, inputs and results stay in the browser. No API key, external coding model or server is involved.

### Try it

1. In **From a prompt**, press **Write Python** on the five-step request. **Run example** should return `[156, 96, 69, 57]`. Change the threshold, multiplier or operation order. Enter positional arguments as a JSON array. A single list uses double brackets such as `[[5, 7, 1]]`. Update or clear the optional expected output when changing inputs.
2. Try **While loop** or **2D search**. The example buttons supply text and test inputs. The code comes from the same prediction path as typing.
3. Choose **From examples** and press **Find formula**. The default five rows yield `(a * b) + (a + b)`. Try `[6, 8]` with expected output `62`. This pair is outside the five shown rows. Enter your own three to sixteen rows of one to three integers with a single integer output, such as `2, 3 -> 11`.

Model outputs can be wrong or malformed. The local runner starts only when requested. It supports small functions and scripts, filters imports and external access, and stops a worker after 2.5 seconds. It calls the first top-level function by name and expects JSON-compatible results. It handles a subset of Python. Classes, HTTP requests and most dependencies need another environment. Always review drafts before using them. Matching one example cannot establish correctness.

## Evidence

| Evaluation | Baseline | SenseLab 22 |
| --- | ---: | ---: |
| MBPP, text only, 500 tasks | SenseLab 21 passed 30 | 39 |
| Ordered transformations, 40 tasks | SenseLab 21 passed 0 | 40 |
| Integer formulas, 80 tasks | Uniform search passed 54 | 58 |

**MBPP** is the best indicator here of broad programming ability. [Task outcomes](benchmark.json) and [harness](benchmark.py) use the [Google Research MBPP split](https://github.com/google-research/google-research/tree/master/mbpp). The browser received each English task description from IDs 11 through 510 once, without the tests or solutions. The harness tested the displayed output in a resource-limited Linux child process against the published base assertions. It binds the first function to the expected name if needed. Syntax errors, runtime errors, unsupported interfaces, restrictions, timeouts and abstentions count as failures. The name-matching heuristic and runtime restrictions can reject good solutions. These are local comparisons under a custom protocol. They cannot be compared directly with vendor leaderboard scores. Only MBPP training IDs were used for the new training corpus. Similar problems can occur across sources and no global decontamination claim is made.

The new version solved 20 tasks that v21 missed and lost 11 previously successful tasks. Both solved 19. The first development run scored 39/500. A subsequent fix addressed two regressions in the older development prompts concerning SQL reads and Fibonacci list output. The final run used the same public test partition. No test-specific training examples were added.

**Ordered transformations** test whether steps learned separately can be composed. The [generator](verify.py) samples 4 to 8 operations per task, includes thresholds above the training range and checks each function on 12 independently computed input/output pairs, including empty lists. The 40 instructions use familiar clause wording and the explicit separator “then”. This is a narrow synthetic challenge. The [full outputs](checks.json) include the previous 60 development prompts for inspection.

**Formulas** use six shown rows per target and 16 different hidden inputs. [The evaluation](formulas.py) generated 80 distinct expression strings across one to four operations using a fresh seed, the same operator vocabulary and similar small integers as training. Some underlying rules can have appeared during training. Guided search fit the shown rows on 65 tasks, but only 58 passed all hidden rows. Uniform scoring fit 62 and passed 54. Both use the same pruning limits. This small comparison cannot establish a general advantage. [Per-task formulas and failures](arithmetic.json) show where a simpler expression coincidentally fit six rows.

A second sampling method drew inputs independently and rejected duplicate input tuples. In that [additional run](formulas.json), 53/80 guided and 49/80 uniform programs passed the hidden rows. The default method samples each input column without replacement for speed. Use `python formulas.py --independent` for the slower alternative. The two runs share a seed and a problem generator, so they are not independent replications.

## Implementation

The full build contains 4,255,261 parameters. It reuses the [six SenseLab 21 writers and original router](../v21/README.md), adds two Python writers and a second router, and trains an independent arithmetic guide. The models are small enough for CPU inference. Each new writer uses four interacting groups of hidden units and a learned matrix of connection gates. Token losses backpropagate through those groups. The writers and routers train separately. This build does not implement online weight updates or general-purpose reasoning.

* [Python tasks](tasks.py) trained for 32 epochs on 4,152 prompt/code pairs from 346 selected MBPP training records with 344 distinct normalized programs. [training.json](training.json) contains the adapted records. Prompt variants include abbreviated and direct forms. The model can memorize familiar programs.
* [Step writer](steps.py) trained for 24 epochs on 9,216 pairs. Each training target is a single clause with start and end markers, giving 280 distinct code segments. At inference the app splits an ordered request on explicit separators, supplies position flags, predicts Python tokens including indentation, function header and return, and concatenates the segments. Some tokens copy integers from the prompt. Nonnegative integers work best. A syntactically valid sequence may contain incompatible steps.
* [Routing](router.py) used 66,135 overlapping topic examples. The [decoder](decoder.js) also uses word specificity, length and syntax heuristics, and prompt shortening. No stored function library is shipped in the HTML. If a user supplies an expected output, a failed example can prompt trials of alternate neural drafts, up to eight total. The expected answer only participates in a comparison. Matching a single example can pick the wrong draft.
* [Arithmetic guide](induct.py) trained on 48,000 generated input/output tasks and used another 3,000 for validation. It ranks nine operators based on numerical relationships across rows, including sign, size, divisibility and equality. [Search](synth.js) constructs expressions from variables and small constants, evaluates intermediate values, merges equivalent behaviors and retains up to 340 candidates per layer. It stops at four operations or about 240,000 combinations. A deterministic formatter wraps a matching expression in Python. The operator ranking is neural, while the search and formatting are conventional algorithms.
* [Local execution](runner.js) uses [MicroPython](https://github.com/micropython/micropython) in a separate temporary worker. It does not save user examples or retrain the model.

## Reproduce

Keep the adjacent v21 directory from the same checkout or release ZIP. [shared.py](shared.py) reuses the v21 training code and corpus. Training the v22 writers saves their weights and metadata in v22. Work from `discovery/v22`. The tested environment used Python 3.12, Node.js 24, PyTorch 2.6.0 CPU and Chromium. Dependency installation requires an internet connection.

```sh
python -m pip install numpy==2.3.5 playwright
python -m unittest test_release
npm ci --ignore-scripts
python build.py ../dist
python -m playwright install chromium
python verify.py ../dist/SenseLab22.html
```

The release checks skip training when PyTorch is absent and skip isolated evaluation without Linux and libseccomp. Run them again with `python -O -m unittest test_release` to exercise optimized Python.

For a full evaluation, run on Linux with libseccomp and use an isolated, disposable environment. These scripts execute generated programs and benchmark assertions. Use only the reviewed release and the checksum-verified dataset. Never run the harness with elevated permissions. Set CHROMIUM to use an existing browser executable. The source data checksum is in [tasks.py](tasks.py).

```sh
python ../v21/build.py ../dist .
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o ../dist/mbpp.jsonl
python benchmark.py ../dist/mbpp.jsonl ../dist/SenseLab21.html ../dist/SenseLab22.html
python verify.py ../dist/SenseLab21.html ../dist/SenseLab22.html
python formulas.py
python build.py ../dist
```

To retrain the new components, use a working copy. These commands overwrite the checkpoints. The selected training data is included, so downloading the full benchmark is optional for training. To re-extract it, use `python tasks.py ../dist/mbpp.jsonl` in place of `python tasks.py`. Random seeds are fixed, but numerical differences across hosts can affect model output.

```sh
python -m pip install torch==2.6.0
python tasks.py
python steps.py
python router.py
python induct.py
python build.py ../dist
```

## Research and credits

The arithmetic experiment adapts ideas from [DeepCoder](https://arxiv.org/abs/1611.01989) and [BUSTLE](https://arxiv.org/abs/2007.14381). The held-out execution checks draw on [EvalPlus](https://arxiv.org/abs/2305.01210). This project has its own architecture and tests. It does not reproduce those papers' results or use their pretrained weights.

MBPP by Austin et al. (2021), Google Research, is used under [CC BY 4.0](../v21/CC-BY-4.0.txt). Adaptations include selecting short examples from IDs 601 through 974, normalization and prompt variants. See [v21 credits](../v21/README.md#sources) for the retained training sources. The browser bundles [MicroPython](MicroPython-MIT.txt) and the Lezer parser with notices in the HTML. Keep appropriate attribution when reusing excerpts.
