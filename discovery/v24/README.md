# SenseLab 24 · Connected Python writers

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 24 tests whether small neural experts can learn to write Python together. It runs locally. The browser does not call an external API, fetch a pretrained coding model or store a library of functions to return.

Open `SenseLab24.html` in desktop Chrome. To build the file from GitHub, follow the instructions below. This is an experimental Python tool for short exercises. Check the generated code before using it.

## Try the actual model

1. Set **Writer** to **Connected Transformer only**. Press **Write Python** on “Keep values > -5 then square them then sum them”. The model should produce a Python function. Press **Run tests**. The three results should be 25, 4 and 0.
2. Change the symbol in “Keep values > 5 then sum them” to less than. For `[[4,5,7]]`, the answers should change from 7 to 4. The list is wrapped in an array because it is one positional argument.
3. Try “Print numbers from -3 to 3 using a while loop” or “Return a <= b”. For the latter, choose two arguments and test `[4,4]` with expected result `true`.
4. Use **Automatic** for the earlier 2D search, class, file and multi-step examples. The heading above the code identifies which writer generated it. **From examples** retains the [v22 arithmetic guide and bounded formula search](../v22/README.md).
5. When a function passes all your tests, **Remember tests** can save the examples and a writer preference for the identical prompt and mode. Check a new generation before running the restored tests. **Clear saved tests** removes the local records. Up to 30 requests are retained. Browser restrictions on file storage can limit memory to this tab. Avoid saving confidential data.

The browser compiles candidate text in MicroPython without executing it. Pressing Run can execute a draft and alternatives. Small functions accept JSON positional arguments and up to five expected results. The runner filters external access and imports and uses a new worker with a 2.5 second timeout per execution. MicroPython differs from CPython. Treat generated programs as untrusted. Matching these examples is limited evidence of correctness.

## Architecture and attribution

- [The new Transformer](model.py) uses causal multi-head attention and a shared token representation. In every block, four feed-forward experts produce hidden activations. A learned matrix mixes their messages and a token-dependent gate weights their contributions. All four participate. The output passes through a common residual connection. The next-token loss updates the shared model, experts, gates and connections together.
- [The experiment](test_core.py) isolates the peer pathway. It verifies that the loss of one expert changes gradients at the other three hidden activations and that detaching the sent activations blocks that path. The test also checks causality, tokenizer round trips and agreement between the cached decoder and the full prefix.
- Each compact run uses 96 channels, three layers, three heads, a 128-token context and 14 epochs. The original connected model has 425,628 parameters. The dense baseline has 424,416. Independent and stopped-gradient controls retain the connected model's allocation. All use seed 2401 and the same data and batch construction. Independent mode disables messages while keeping the shared attention and token gate. Stopped mode uses the messages in the forward pass and detaches their source gradients. The nearly matched parameter counts do not imply exactly equal compute.
- [Training data](examples24.py) contains 6,016 rows with repeats, including 160 execution-checked correction pairs repeated three times. For corrections we run internally generated expressions, record an incorrect comparison and the observed and desired values, and supervise the correct code. This is supervised correction training. No reinforcement learning or on-device weight updates are claimed.
- [The second training stage](adapt.py) starts from the quantized connected checkpoint and adds 2,160 alternative phrasings with 2,600 prior examples for six epochs. The resulting model has 428,508 parameters. This was a post hoc response to a failed phrasing test. It received additional training, so comparing it to the unadapted controls cannot isolate a benefit of expert communication.
- [Browser inference](transformer.js) performs the attention, peer mixing and token decoding in JavaScript, using a key/value cache. The codec preserves source text and backs off to UTF-8 bytes. The [prompt policy](policy.js) normalizes common phrases and case, supplies loop direction when missing and replaces up to three numeric magnitudes with copy slots. Operators and signs remain separate. A few explicit checks reject missing operands, unsafe loop patterns and incomplete drafts. The decoder can still misunderstand prompts, especially unusual phrasing or new identifiers.
- **Automatic** routes comparisons, signed literals and some collection requests to the compact Transformer. Other tasks still use the ten [v23 writers and reviewer](../v23/README.md), which remain separately trained. A [logistic classifier](arity.py) trained on 27,160 distinct prompt and argument-count pairs adjusts their ranking. It classified 60 of 89 eligible MBPP validation interfaces correctly. Always predicting one argument got 51. The optional argument selector filters simple function signatures. It cannot fully parse every Python signature.
- On a failed list comparison the new model can condition another prediction on the failed operator, input, actual value and expected value. The interface retains the original code unless a distinct candidate passes all supplied cases. The earlier writers keep their own alternate-draft search. The memory stores user-approved passing tests and the prior writer name. It never supplies stored code as a prediction.

## Evidence

[All results](results.json) · [500-task benchmark](benchmark.json) · [Exact overlap](overlap.json)

| First displayed answer | v23 | v24 |
| --- | ---: | ---: |
| Passed | 50 | 51 |
| Runtime error | 209 | 202 |
| Failed an assertion | 176 | 176 |
| No displayed answer | 56 | 60 |
| Terminated, restricted or interface mismatch | 9 | 11 |

Two tasks became correct and one regressed. **All 51 passing answers were exact training strings.** Of the 440 displayed answers, 342 matched a training output. The [overlap audit](overlap.py) compares SHA-256 hashes of literal outputs with training targets before substituting numeric slots. Even small edits can prevent a match. Each writer predicts tokens and may memorize familiar solutions. The results provide no evidence of a new successful algorithm on this benchmark.

Before and after the wording update, the automatic interface returned identical text on all 500 tasks. One failure changed from a runtime error to a terminated process. The observed difference from v23 cannot be credited to the extra wording training. It reflects the combined system, including a new argument-count estimator and routing rules.

The benchmark used Google Research MBPP IDs 11 to 510. The offline page received the English prompt alone, without tests or signatures. The first displayed response was checked in CPython by the same [restricted harness](../v22/benchmark.py) used previously. It binds a function name alias when needed. All abstentions and restrictions count as failures. This regression set has been used repeatedly. These scores are unsuitable for a direct comparison with vendor leaderboards that use different prompts, tests and budgets.

### Controlled tests of new combinations

| Raw checkpoint | Familiar wording | Reworded | Third phrasing |
| --- | ---: | ---: | ---: |
| Dense Transformer | 60 | 36 | 41 |
| Independent experts | 60 | 10 | 14 |
| Peer gradients stopped | 60 | 29 | 42 |
| Connected experts | 60 | 0 | 23 |
| Connected, extra wording training | 60 | 60 | 42 |
| Dense, same extra training | 60 | 60 | 52 |
| Larger mixed pilot | 31 | 17 | 2 |

**The connected model did not beat the dense model.** The result supports using varied phrasing in training. This single-seed comparison provides no accuracy advantage for the peer connections. The connected version remains in the app so its behavior can be tested directly. Use the dense checkpoints for comparisons.

[The behavioral test](measure.py) checks six combinations of a filter and a transformation excluded from the compact training generator. Each combination has five ways to return or aggregate the results and two thresholds. A task passes only when all fifteen independently computed list tests pass. The three columns describe the same 60 underlying tasks. The second phrasing exposed a weakness and motivated the extra training stage. The third phrasing was added after that failure, before the revised weights were evaluated. This is exploratory evidence on a small synthetic task family with familiar components. It does not establish general algorithm invention.

After a false positive in the pilot, three additional arrays were applied to all stored predictions. Testing only values on one side of the threshold caught a less-than comparison that had passed the original minimum-of-not-equal tests. The pilot's first score fell from 32 to 31. All other totals were unchanged. A regression test covers that case.

The table measures raw Python neural decoding with a 58-token generation limit and numeric slots. UI rules, saved preferences, guarded decoding and legacy routing can change displayed results. [The parity check](parity.cjs) matched the JavaScript implementation in the final HTML against the adapted Python predictions on all 180 prompts. [Offline integration checks](verify.py) cover signed bounds, comparison direction, 2D search, argument selection, examples, conflicting expectations, persistence, a mobile viewport and Python downloads.

### Separate CPU pilot

The larger checkpoint has 21,774,456 parameters, six layers, 512 channels and a 256-token context. [The data mixer](pretrain.py) uses earlier open-source exercises, source completion and the new synthetic examples. One epoch included 7,525 sequences with 313,317 tokens including prompts and control tokens. This short run tests the training and inference pipeline. It is severely undertrained and uses a different training mix and budget than the compact runs. Its results cannot establish how quality scales with size. Only the compact adapted Transformer runs on the new browser path. The larger weights are available through the Python command line.


## Reproduce

Use Python 3.12, Node.js and npm. Keep the version directories together. The ZIP includes the HTML and the four source directories used in its build. From the checkout or extracted archive root, run the following.

```sh
cd discovery/v22
npm ci --ignore-scripts
cd ../v24
python -m pip install numpy==2.3.5
python build.py ../dist
```

For evaluation use a disposable Linux environment without sensitive files. The harness executes generated Python under process and syscall restrictions and requires libseccomp. Use the installed Chromium path in CHROMIUM if needed. After installing the dependencies and downloading the data, the browser checks run offline.

```sh
python -m pip install torch==2.6.0 scikit-learn==1.8.0 playwright==1.62.0
python -m playwright install chromium
python -m unittest -v test_core
python generate.py 'sum squares of values > -12'
python verify.py ../dist/SenseLab24.html
python measure.py dense independent stopped connected adapted dense_adapted pilot
node parity.cjs ../dist/SenseLab24.html
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o ../dist/mbpp.jsonl
python evaluate.py ../dist/mbpp.jsonl ../dist/SenseLab24.html
python overlap.py
python report.py
```

The raw command-line generator takes a short, lower-case prompt. It applies numeric slots and greedy prediction without the browser's routing or safeguards. Use `--weights pilot` to inspect the separate large run. The default is the compact adapted model.

### Retraining

Run on a working copy because these commands replace checkpoints and reports. PyTorch versions and numerical kernels can affect outcomes. The CPU run used the following settings.

```sh
python train.py --out connected
for mode in dense independent stopped
do
    python train.py --mode "$mode" --threads 2 --out "$mode"
done
python adapt.py
python adapt.py --dense
python train.py --large --epochs 1 --lr .00075 --batch 32 --threads 5 --out pilot
python arity.py ../dist/mbpp.jsonl
python build.py ../dist
```

Repeat the evaluations after retraining. The trainer also accepts `--device cuda` on a suitable installation and `--extra examples.jsonl` for additional permissioned data. Each line contains a code field and an optional prompt. Records without a prompt use next-token source completion. This small trainer loads examples in memory, drops sequences longer than the context and saves quantized inference weights. It has no distributed training or optimizer resume support. Use a separate output path for experiments. The included build expects the original compact model settings.

## Data and licenses

The larger run adapts pre-existing exercises and code from v21 and v22, including [Google Research MBPP](https://github.com/google-research/google-research/tree/master/mbpp), 30 seconds of code, Keon and TheAlgorithms. The selected MBPP training records use IDs 601 to 974. The test split is used for scoring. The older model sources, program records, MIT and CC BY notices and adaptation details are included in those directories. The HTML also embeds attribution for the Lezer parser and MicroPython. Review relevant licenses before redistributing excerpts.
