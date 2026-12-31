# SenseLab 23 · Generate and test small Python functions offline

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 23 is an experimental Python assistant. Its ten local neural writers predict code one token at a time. A learned reviewer ranks the drafts. No external coding model, inference service or API key is involved. On a 500-problem Python benchmark, **50 drafts passed**. This build is useful for experimenting with short functions and checking examples. It is unreliable for general programming.

## Try it

Open `SenseLab23.html` in a recent desktop Chrome browser. If you have the source checkout, build the file using the steps below. Prompts and tests stay local.

1. Press **Write Python** on the default request for the sum of cubes of even numbers. Inspect the generated code, then press **Run tests**. The three expected results are 72, 208 and 0.
2. Choose **+ Add test**. For a single list argument enter `[[0, -4, 5]]` and expect `-64`. Try changing the expectation to an incorrect value. A failed test shows the actual result. For multiple arguments, use a JSON array such as `[[[1, 2], [4, 9]], 9]` for a matrix and target.
3. Try **2D search**, **Remove vowels** or **While loop**. Example buttons fill the prompt and sample inputs. They use the same code generation path as typing.
4. Under **From examples**, enter 3 to 16 integer examples. The inherited neural guide ranks arithmetic operators and bounded search fits an expression. Several formulas can fit the same examples. Check a fresh input.

The page parses drafts and compiles candidates in a temporary MicroPython worker before display. Clicking Run executes the displayed draft. With expected results, the prompt mode may run alternative predictions automatically after a failure. It tries up to eight drafts including the original and switches only when a candidate passes every supplied case. An edit invalidates pending results. The runner calls the first top-level function with positional arguments, uses JSON values with exact comparison and allows up to five tests. Each execution gets a fresh worker with a 2.5 second timeout. Imports and external access are filtered. MicroPython differs from desktop Python. Treat generated code as untrusted and review it before use. Passing a few examples offers limited evidence.

## How well does it work?

[Per-task results](benchmark.json) · [Evaluation driver](evaluate.py) · [Execution harness](../v22/benchmark.py)

| Outcome on the 500 MBPP test descriptions | v22 | v23 |
| --- | ---: | ---: |
| Passed the published base tests | 39 (7.8%) | 50 (10.0%) |
| Runtime error | 175 | 209 |
| Failed assertion | 132 | 176 |
| Syntax error | 140 | 0 |
| No draft displayed | 6 | 56 |
| Missing function, test interface, restrictions or termination | 8 | 9 |

The net improvement was 11 tasks. The new version solved 16 previously missed tasks and lost 5 previously solved ones. More code now reaches execution, where errors in function signatures and behavior can surface. Syntax filtering can also suppress answers. There is no ablation isolating the reviewer from the other changes.

The browser received only the English description for each [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) task from ID 11 through 510. The first displayed answer was scored. Tests, expected answers and repair attempts were excluded from generation. A separate Linux process ran the original assertions with resource limits and syscall restrictions. It can bind the first function to the expected name. Interface matching and restrictions can reject valid answers. All 500 problems contribute to the denominator. Two runs produced identical task outcomes. Prior versions used this test set for evaluation, so the comparison is a regression measurement. Similar exercises may occur across corpora.

For scale, [DeepSeek-Coder, Table 3](https://arxiv.org/abs/2401.14196) reports 70% for its 33B instruction model with few-shot MBPP prompts. SenseLab receives plain descriptions under a different harness. A controlled comparison would require identical prompts, tests and inference budgets.

### Narrow development checks

[Predictions and results](checks.json) · [Test generator](verify23.py)

- All 40 sequences of four to eight familiar transformations passed on 12 arrays each. SenseLab 22 already passed this suite.
- All eight predicate and operation combinations excluded from the new collection writer passed on 12 arrays each. The parts and phrasing resemble training. Other training sources may contain similar operations.
- Browser checks cover the two original failures involving a while loop and a 2D search, contradictory expectations, invalid JSON, formula fitting, mobile layout and desktop downloads. The mobile check uses a Chromium viewport.

These checks cover a narrow vocabulary. They give no evidence of reliable work on arbitrary algorithms, multi-file projects or production changes.

## Training and inference

The complete build contains 5,979,018 parameters. It inherits the [v21 writers](../v21/README.md) and [v22 components](../v22/README.md). The three new components were trained from scratch on CPU.

| Component | Training pairs | Distinct program texts | Parameters | Epochs |
| --- | ---: | ---: | ---: | ---: |
| [Collection operations](corpus.py) | 8,892 | 342 | 218,604 | 21 |
| [Python utilities](skills.py) | 5,496 | 222 | 310,648 | 28 |
| [Reviewer](reviewer.py) | 34,556 | 1,933 | 1,194,505 | 24 |

Training pairs include synthetic variations. The reviewer reuses writer examples. Adding the three row counts would overstate the number of independent problems. Each new writer learns from next-token prediction. Its four groups exchange learned messages, and gradients propagate through those connections. The writers train separately. The reviewer learns paired text and code representations with a contrastive loss and a routing objective. It also uses four connected groups. Reviewer weights use per-tensor int8 quantization in the checkpoint and expand at build time. The browser includes weights and vocabularies. Training examples are separate from the inference payload.

[Decoding](decoder.js) combines the reviewer's similarity score with token confidence, routing and explicit checks for details such as loop type. It can try normalized phrasings and different writers. Ordered transformations use clause-level decoding. The result can repeat a memorized training solution. Scores are uncalibrated. There is no online weight update in the browser.

Related research includes [CodeRanker](https://arxiv.org/abs/2206.03865) and [Coder Reviewer](https://arxiv.org/abs/2211.16490). SenseLab uses its own small dual encoder.

## Rebuild

Keep the three version directories together. Use Python 3.12 and Node.js with npm. Run the following from the repository or extracted archive root.

```sh
cd discovery/v22
npm ci --ignore-scripts
cd ../v23
python -m pip install numpy==2.3.5
python -m unittest test_models
python build.py ../dist
```

Open `../dist/SenseLab23.html`. The build also writes a ZIP with the demo, training sources, checkpoints, credits and evaluations.

### Reproduce the evaluations

Run from this directory on Linux with libseccomp, Chromium dependencies and a disposable isolated environment. The harness executes generated Python and should run without credentials or sensitive files. It replaces the local evaluation reports. The MBPP loader checks the download against a pinned SHA-256 digest.

```sh
python -m pip install playwright
python -m playwright install chromium
python verify23.py ../dist/SenseLab23.html
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o ../dist/mbpp.jsonl
python evaluate.py ../dist/mbpp.jsonl ../dist/SenseLab23.html
python -m unittest test_models
```

### Retrain the three new components

Use a working copy. Training overwrites the local checkpoints and metadata. Hardware and library differences may affect the results. Re-run the evaluations after retraining and rebuild to refresh the ZIP.

```sh
python -m pip install torch==2.6.0
python corpus.py
python skills.py
python reviewer.py
python build.py ../dist
```

See the v21 and v22 READMEs for the earlier training procedures. MBPP adaptations use training IDs only. The earlier sources include Google Research MBPP and 30 seconds of code under CC BY 4.0, as well as MIT-licensed contributions from Keon and TheAlgorithms. Check the source credits and licenses in the demo and version directories before redistributing code. The demo also includes Lezer and MicroPython.
