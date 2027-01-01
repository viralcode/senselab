# SenseLab 28 · Python generation and learning from tests

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 28 is a local research prototype. It adds two experiments alongside [the v27 workflow writer](../v27/README.md). They use different models and measure different abilities. No external model or inference API is used.

## Try it

Open **SenseLab28.html** in desktop Chrome with JavaScript enabled. The page includes all inference weights and a local MicroPython interpreter. On a phone, a file preview may disable scripts. Use an actual browser. The page was tested offline in Chromium at 390 pixels wide.

* **Open writer** accepts arbitrary short text plus an optional Python prefix. It predicts raw Python one token at a time with one attention cache for the entire prompt and generated program. No 66-instruction validator or function retrieval runs on this path. Select either trained checkpoint. Try “create a search for a 2d array” with arguments `[[[1,2],[3,4]],3]`. An answer of `[1,0]` is the row and column using zero-based indexing. The search and while-loop prompts were deliberately included in training.
* **Learn from tests** takes integer list pairs. The default first two pairs suggest doubling. The third includes negatives and rules that out. Click **Find a program**, inspect the hypothesis, then **Run Python on all tests**. Only choose **Learn this result** if it reflects your intent. A different rule might fit all the observations.
* **Workflows** preserves the earlier writers and the separate 66-instruction route. The header on a draft identifies the writer used. Earlier automatic mode still has [the v27 benchmark limitations](../v27/README.md).

## Open writer

The shared Transformer has three layers, width 128 and 1,385,660 parameters. Each layer has four interacting feed-forward experts. Attention carries the original request and previous output tokens across clauses. The training loss backpropagates through the routing weights, peer messages and each expert. The architecture has 2,048 positional embeddings. Training used windows of 256 tokens. The demo caps input at 160 and the whole sequence at 256. The open prompt interface does not imply general coding ability.

[Source preparation](repositories.py) verifies five archive hashes and parses functions without importing them. The training pool includes tests and methods. It contains 61,515 distinct normalized functions from NumPy, pandas, Django and scikit-learn, plus 4,500 generated workflows. Functions are paired with a short description or function name. For 3,614 functions the prompt also contains names of functions called in the same file. Flask is held out of the new writer, including tokenizer construction. Deduplication checks exact normalized bodies. Related algorithms and near duplicates can remain. See [notices](NOTICES.txt) and [manifest](corpus.json).

* The [base run](progress.json) trained from scratch for 1,600 optimizer steps with 247 additional replay batches. It processed 3,782,656 token positions including replay, with 3,378,845 supervised positions. It sampled 12,800 of 50,135 packed windows. The 12,834,516 tokens prepared on disk exceed actual training exposure. [Coverage audit](audit.json) counts partial and complete rows.
* [Instruction tuning](instructions.py) takes the quantized base through 720 updates, mixing 1,396 short instructions with further repository batches. It holds out 41 complete filter, transform and aggregation combinations. No target body for these combinations appears in the generated instruction training set.
* [Further tuning](broaden.py) adds 460 updates mixing paraphrases and human-written MBPP training exercises from the existing v22 training partition, restricted to task IDs 601–974. Both releases use int8 weight matrices. The first experimental run at 700 base steps motivated adding this second stage.

### What worked and what failed

| Test | [Repository + instructions](direct-results.json) | [Plus human exercises](mixed-results.json) |
| --- | ---: | ---: |
| Held-out combinations, seven tests each | 41/41 | 40/41 |
| Same prompts prefixed with “could you please” | 39/41 | 38/41 |
| Next token on Flask given correct prefix | 25.96% | 20.93% |
| MBPP text-only programs passing | 1/500 | 0/500 |
| MBPP passes outside exact training matches | 0/500 | 0/500 |

The first checkpoint stays selected. The 41 generated tasks use familiar operations and wording. The prefix test changes only one phrase. It is a development check, since the 700-step experiment already exposed this failure. The additional 638 encoded exercise pairs and 3,125 generated prompt variants did not improve generalization. The second checkpoint generated 246 syntactically invalid submissions on MBPP. Both versions are unreliable outside their narrow training distribution.

Of 66,015 prepared rows, the 1,600-step base run saw at least one target from 24,926 and all targets from 9,158. The audit counts coverage across packed windows rather than the number of complete examples in one window. Flask accuracy uses 123,226 target positions from the first 256 predictions per function on 1,032 functions. It does not measure complete-program correctness.

For MBPP, the judge checks the first complete greedy response to each description, task IDs 11–510. It aliases the generated function to the public name expected by the tests. Incomplete generations and prompts over budget count as abstentions. This is a custom protocol. The writer has no access to tests. Of the 500 submissions, 249 matched a prepared target exactly for the first model and three for the second. Task 88, a frequency counter, was the only pass. Its output reproduced an instruction target. The overlap audit does not detect near copies. No gains on broad programming were established. These scores isolate the new open writers. They do not rerun or replace the older Automatic mode's 51/500 result.

## Learning from tests

The planner takes the original inputs, current execution results, target values and a weighted history of actions. Four interacting groups share hidden features. Each prediction ranks 21 operations. A symbolic search tries compositions up to four steps, drops equivalent states and reopens the search on a failing example. Increasing beam widths of 6, 24 and 96 are followed by a bounded depth-first search if needed. This last search can enumerate the finite space and accounts for much of the coverage. JS interprets primitive operations and emits Python expressions. This path does not train a language model to produce free-form algorithms.

Inputs are 2 to 12 different integer lists of at most 32 elements. Intermediate and target values must stay within one billion in magnitude. There is no promise of extrapolation. A local disagreement check tries one-edit alternatives and proposes a distinguishing input when it finds one. It can miss ambiguous rules.

[Planner training](policy.py) used 48,000 synthetic intermediate states. For each state all 21 next actions were executed, for 1,008,000 candidate evaluations. The supervised checkpoint is the default. The experimental policy drew four actions per state over three further epochs, reusing cached rewards. Of 144,000 sampled groups, 81,548 had varying advantages. The 564 updates also include supervised loss. [Learning log](learning.json)

| Experiment | Outcome on complete Python programs |
| --- | --- |
| [Three operations, limited search](search-results.json) | 81/160 distance only, 93/160 supervised, 89/160 with reward training |
| [Four operations, beam only](wide.json) | 54/160 narrow neural beam, 108/160 widening neural beams, 110/160 widening distance baseline |
| [Four operations, clarification](active.json) | 102/160 before clarification, 103/160 after |
| [Four operations, final extended search](exact.json) | 147/160 before clarification, 149/160 after. The distance baseline scored 147/160 and 152/160 respectively |

These are different seeded sets. Compare methods within a row. Each task supplies four pairs. The judge runs emitted Python on those pairs and 16 other inputs. In the final set the planner requested one additional labeled observation for 25 tasks. A synthetic target program supplied the answer. Two incorrect programs became correct. Eleven still failed. The baseline uses the same interpreter and search with uniform action scores, breaking ties by operator order and ranking partial states by output distance. These experiments do not demonstrate a general advantage from neural ranking.

Training uses sequences of one to three operations. For three-step tasks the held-out base-21 sequence IDs are divisible by seven, which selects three final operations. Four-step sequences were excluded entirely. All operations are familiar. Semantically equivalent programs can have different IDs. The evaluator constructs targets with the same JS primitives and tests emitted Python in the v22 restricted subprocess. The experiment measures composition within that language.

### Local updates and forgetting

The base weights remain frozen. The browser updates a 21 × 79 residual matrix with six passes of softmax cross-entropy gradients on the verified trajectory and earlier examples. It rejects a change if the new lesson loss fails to improve, previous loss increases by more than 0.025, or any saved lesson decodes to different Python. Storage holds up to 12 sets of input/output examples and the adapter. There is one undo level per session and a clear button. Storage is tied to the browser and may be unavailable for local files. Avoid sensitive examples. Retention checks cover saved examples only. Neither the open writer nor the older writers are retrained by this button.

## Model scale and efficiency

[Paired experiment](control.json) on 256 held-out Flask functions, truncated to 96 positions, averaged across three seeds. Both networks see three epochs with aligned initialization of common layers, batches and tokenizer. These are next-token diagnostics with the true prefix.

| Training rows | Dense loss | Connected loss | Dense accuracy | Connected accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 4.588 | 4.627 | 13.86% | 11.74% |
| 1,000 | 3.168 | 3.150 | 25.65% | 25.28% |

Dense has 369,920 parameters and connected has 370,472. The small difference in loss at 1,000 rows does not establish a sample-efficiency advantage.

[Scale tests](scale.py) performed three real SGD updates at each size on CPU. They use post-accumulation gradient hooks to release gradients layer by layer. Each saw 192 token slots with 140 supervised targets. All recorded losses are before and after updating on the **same** batch. The weights were discarded. These tests verify training mechanics only.

[103,975,192 parameters](100M.json) · [499,844,340 parameters](500M.json) · [1,007,732,312 parameters](1B.json)

## Research used

* [Contextualized Code Pretraining, 2026](https://arxiv.org/abs/2605.17957) motivated adding same-file call names. This implementation uses a cheaper signal than full caller context.
* [CrossBeam](https://arxiv.org/abs/2203.10452) motivated neural guidance from partial executions and search history.
* [Anchored Self-Play for Code Repair, ICML 2026](https://proceedings.mlr.press/v306/choi26f.html) motivated retaining supervised signals while optimizing execution rewards and testing for regressions. SenseLab uses a fixed exercise generator.
* [CaLLM, 2026](https://arxiv.org/abs/2610.36994) motivated isolating updates from the frozen network. SenseLab uses one small residual adapter and replay. It does not implement prototype routing.

These are adaptations. The reported numbers come from this project.

## Reproduction

Keep discovery/v21 through discovery/v28 together. Use Python 3.12 and Node 24. The Python benchmark requires Linux with libseccomp. Use a disposable environment without sensitive files or credentials. The v22 judge runs generated Python in restricted child processes. Review code before running it outside the judge. The browser runner supports selected MicroPython functions, with separate workers and timeouts.

### Check the release

```sh
cd discovery/v28
python -m pip install numpy==2.3.5 torch==2.6.0 playwright==1.62.0 scikit-learn==1.8.0
python -m unittest -v test28.py
python direct.py "create a search for a 2d array"
python direct.py "keep even numbers then cube each then return the sum" --model mixed
npm --prefix ../v22 ci --ignore-scripts
python build28.py dist
python -m playwright install chromium
python browser28.py dist/SenseLab28.html direct
python ../v27/browser27.py dist/SenseLab28.html
```

Alternatively give build28.py the path to the original v27 page using `--base`. Set CHROMIUM to a local Chromium executable if needed. The two browser tests check new and retained behavior separately. The second selects the earlier workflow models.

### Train and evaluate

Use a fresh working copy. The commands below overwrite local weights and reports. Source archives and raw training shards are rebuilt in runs/. Downloads require internet. Training and inference use no third-party model weights. Numeric kernels can affect greedy decoding and results.

```sh
python repositories.py runs
cmp runs/data/manifest.json corpus.json
python ../v25/engine.py runs/data runs/base --width 128 --layers 3 --length 256 --batch 8 --steps 1600 --interval 100 --lr .001 --threads 3 --max-branches 0
cp runs/base/writer.json runs/base/writer.npz runs/base/progress.json .
python instructions.py writer runs/data direct
python broaden.py
python compare.py runs/data
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o runs/mbpp.jsonl
python score.py direct runs/data runs/mbpp.jsonl direct-results.json
python score.py mixed runs/data runs/mbpp.jsonl mixed-results.json
python audit.py runs/data
node tasks.cjs > runs/traces.ndjson
python policy.py runs/traces.ndjson
python evaluate.py
python evaluate.py --wide
python evaluate.py --active
python evaluate.py --exact
```

The score command verifies the benchmark checksum and passes only task descriptions into the writer. The adapted [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) training records come from [the v22 partition](../v22/training.json), Google Research, Austin et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are normalized and filtered, with shortened question variants. The 700-step development run used snapshot.py on the in-progress checkpoint followed by instructions.py. Use the same 1,600-step schedule with `--stop-at 700` to recreate that checkpoint.

### Capacity checks

```sh
python scale.py 100M runs/data 100M.json --smoke 3
python scale.py 500M runs/data 500M.json --smoke 3
python scale.py 1B runs/data 1B.json --smoke 3
```

Omit `--smoke` and give a run directory to use the restartable AdamW trainer. For example, `python scale.py 100M runs/data runs/large --device cuda --length 256 --batch 4 --steps 1000 --interval 100`. That GPU command was not run. Check device memory and disk space before scaling. The full trainer retains optimizer state and gradients. The small corpus will repeat on long schedules.
