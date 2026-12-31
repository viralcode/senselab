# SenseLab 25 · Training connected Python writers

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 25 adds a restartable training loop, growing neural experts, experience replay and a Python execution judge. Two checkpoints serve different purposes. Both descend from SenseLab 24. Neither uses a third-party language model or a remote inference service.

| Checkpoint | Parameters | Context | What ran |
| --- | ---: | ---: | --- |
| [writer](progress.json) | 25,128,574 | 2,048 | CPU training for 48 steps with growth and replay. Available in Python. |
| [policy](learning.json) | 428,508 | 128 | 250 episodes of execution feedback with replay. Available in Python and in the browser. |

For the browser, open **SenseLab25.html** in desktop Chrome. Select **Connected Transformer only** to isolate the small neural writer. Try “Keep values > -5 then square them then sum them” and press **Run**. Automatic mode also uses ten earlier neural writers and a reviewer. Look at the label above a draft to identify its source. The local tests can remember examples and preferences. Training happens in Python. The browser never updates weights or loads the 25M checkpoint.

## What changed in measured performance

| Test | Earlier checkpoint | SenseLab 25 |
| --- | ---: | ---: |
| Correct next token given the true prefix, 64 new workflows | 1,217 / 4,751 (25.6%) | 2,708 / 4,751 (57.0%) |
| Complete workflow passes, 16 other workflows | Unmeasured | 0 / 16 |
| Browser, 500 public MBPP tasks | 51 / 500 | 51 / 500 |
| Compact writer, 60 direct and 60 paraphrased prompts | 120 / 120 | 120 / 120 |
| Compact writer, harder wording | 42 / 60 | 42 / 60 |
| Compact writer, new wording and thresholds | 54 / 60 | 54 / 60 |

The first row compares a reconstruction of the v24 warm start with the exported v25 research writer. The answers are supplied one token at a time for this diagnostic. [Mean cross-entropy](validation.json) fell from 4.52 to 1.55. On free generation, 13 out of 16 drafts were empty or incomplete, two had syntax errors and one failed at runtime. Workflow checks use the same fixed generator to derive expected answers, so they measure reproduction of that specification. These very small tests cannot establish general programming ability.

The [compact comparison](results.json) scores greedy drafts against 15 independently computed checks per task. All three checkpoints, including the [no-replay run](control.json), tied on every aggregate. Both new runs sampled 1,500 drafts. Sampling and replay share a random stream, so their prompt sequences can diverge. This comparison does not isolate a causal benefit of replay. The six reserved comparison and transformation pairs are excluded from compact exercises and rewards. The separate large corpus may contain similar operations. These are internal diagnostics. Reusing the v24 tests makes them regression checks.

The [browser evaluation](benchmark.json) used public task IDs 11–510, one text-only prompt per task, the first displayed draft and the v22 restricted judge with function-name adaptation. All 500 output hashes matched v24. Of the 440 displayed drafts, [342 were exact matches](overlap.json) to earlier training targets, including all 51 passes. Excluding benchmark IDs does not eliminate equivalent exercises elsewhere. This is a custom benchmark protocol. There is no demonstrated improvement in general coding accuracy.

## Training design

- **Data.** [20 shards](corpus-manifest.json) hold 500,004,157 tokens in 4,872,892 rows. There are 356,511,775 supervised positions. 4,866,873 rows combine five stages of synthetic list or text processing. The remaining 6,019 rows come from previous SenseLab exercises and source completions. See [sources, licensing and format](DATA.md). Millions of combinations can share the same algorithm.
- **Sampling.** Memory-mapped files, checksums and a fixed permutation per epoch allow deterministic access. Packed records are separated by end markers. Attention can see prior records within a window. A record can straddle windows. Loss covers code and end markers. The last batch may wrap to the next epoch.
- **Connected experts.** Each of six causal Transformer layers has four jointly trained experts. A learned mixing matrix and token-dependent routing send gradients through related experts. Four consecutive losses above 2.0 triggered one new residual branch per layer at step 4. Zero output weights preserve the prediction at creation. Growth is bounded. A threshold breach is a heuristic and does not identify a new concept.
- **Training.** The CPU pilot continued the v24 pilot weights. It processed 48 fresh windows (98,304 input slots) plus 7 additional replay windows, totaling 112,640 slots and 80,464 supervised targets. This is about 0.02% of one pass in fresh slots. Loss-weighted sampling draws from a bounded reservoir. AdamW, clipping and gradient accumulation operate on the combined target count. Single-device CUDA supports BF16 where available. Only CPU was exercised.
- **Execution feedback.** For each compact prompt, the policy sampled six programs. A pass requires 12 checks. Duplicate drafts reuse the same verdict within an episode. Of 1,500 sampled drafts, 1,379 passed during training. Only 53 groups had different rewards and supplied a policy gradient. Within each group, subtracting mean reward weights the token log probabilities. The other loss rehearses eight earlier exercises and up to two successful experiences sampled by similarity to a frozen prompt embedding. SQLite stores attempts and outcomes. The model uses its learned weights when answering.
- **Large writer feedback.** The same trainer accepts a large export. With no successful sample, it applies a separately logged supervised correction from the generator. In the [two-episode smoke test](workflow-smoke.json), all six drafts had syntax errors, leading to two supervised updates and zero policy-gradient updates. That run used a separate output directory and did not replace the evaluated writer.
- **Splits.** The largest upper bound for generated training IDs in this manifest is 5,579,760. Large feedback uses 5,700,000 through 5,999,999, evaluation starts at 6,000,000 and validation starts at 6,100,000. These splits hold out combinations of known fragments. Recheck the ranges when changing the corpus.

## Run from the repository or extracted source archive

Use Python 3.12. Keep discovery/v21 through discovery/v25 together. The execution judge uses Linux, libseccomp and a forked child with time, memory and syscall limits. Use a disposable environment without sensitive files or credentials. Review generated code before running it elsewhere. Training checkpoints and input files must come from a trusted source.

```sh
cd discovery/v25
python -m pip install numpy==2.3.5 torch==2.6.0 playwright==1.62.0 scikit-learn==1.8.0
python -m unittest -v
python inference.py 'return squares of values > 13'
python validation.py
```

Use a compatible PyTorch CUDA build for GPU training. A GPU is optional for the CPU tests. The unit tests cover data corruption, masks, causal and cached inference, cross-expert gradients, growth, policy-gradient direction, memory recovery and a bitwise interrupted-versus-uninterrupted CPU comparison.

### Corpus and supervised training

Extract SenseLab25-TrainingData.zip under `runs` or use the first command to rebuild it. The builder requires a fresh directory. Allow at least 1.1 GB for the uncompressed data and extra space for checkpoints. The training loop verifies every shard on opening.

```sh
python corpus.py runs/data
cmp runs/data/manifest.json corpus-manifest.json
python engine.py runs/data runs/pilot --warm --steps 48 --interval 8 --stop-at 8
python engine.py runs/data runs/pilot --warm --steps 48 --interval 8 --resume
```

For a fresh single-GPU run over the corpus, omit the step limit. Tune the microbatch for available GPU memory. Repeat with `--resume` after an interruption.

```sh
python engine.py runs/data runs/full --warm --device cuda --batch 4 --accumulate 4 --interval 250 --validate 64
```

For the optional SenseLab25-Resume.zip, extract beside the data under `runs`. The archive includes the full-precision training state, optimizer, growth, cursor, replay memory, RNG states and separate compact policy runs. Work on a copy. The first command below extends the short schedule to one pass, stops after eight more updates and rewrites the checkpoint. The second resumes the extended schedule. This changes the learning-rate schedule going forward. It cannot recreate training with the longer schedule from the beginning.

```sh
python engine.py runs/data runs/run --warm --resume --extend --stop-at 56 --validate 32
python engine.py runs/data runs/run --warm --resume --validate 32
```

The supervised trainer writes resume.pt and progress.json at intervals and exports writer.json and writer.npz on completion. For quantized inference use `python inference.py 'your prompt' --weights writer`. A missing end marker triggers an error instead of returning an incomplete draft.

### Execution learning and scoring

Run these in clean output directories. Adjust the directory names if the optional resume package is present. The compact policy starts from the v24 adapted weights. The large feedback run starts from the v25 writer. The SQLite file and policy.pt must remain together for resumption.

```sh
python reinforce.py runs/new-rl --episodes 50
python reinforce.py runs/new-rl --resume --episodes 250
python reinforce.py runs/new-control --no-replay
python reinforce.py runs/linked --writer writer --episodes 2 --group 3 --temperature 0.8
python assess.py runs/new-control
```

The evaluation and builder use the exported policy and writer in this directory. To evaluate a new run, work in a copy and replace its policy.json and policy.npz with the new pair. Replace writer.json and writer.npz together for the research model. Rerun evaluation and keep the new progress and learning reports with the correct weights. Reports can differ across hardware and library versions.

### Rebuild the offline demo and audit it

Use Node.js and npm. The browser only needs the built HTML. For the full benchmark, download the pinned public MBPP file. Its checksum is verified by the v22 loader. The following commands overwrite evaluation reports in the working copy.

```sh
cd ../v22
npm ci --ignore-scripts
cd ../v25
python build.py ../dist
python -m playwright install chromium
python ../v24/verify.py ../dist/SenseLab25.html
node parity.cjs ../dist/SenseLab25.html
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o ../dist/mbpp.jsonl
python evaluate.py ../dist/mbpp.jsonl ../dist/SenseLab25.html
python overlap.py
```

The parity test checks all 180 earlier direct, paraphrase and transfer outputs against the PyTorch draft hashes. The browser checks run offline with a mobile viewport. Set CHROMIUM to a local Chromium executable if needed.
