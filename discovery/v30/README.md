# SenseLab 30 · Learning reusable Python steps

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 30 builds on the [v29 Python Studio](../v29/README.md). It adds a 97,110-parameter instruction layer, a 7,947-parameter API extension, 23,205 recurrent model parameters and 534 numeric role parameters to the frozen 910,383-parameter neural checkpoint (1,039,179 total before optional lessons) and supports two to six explicitly separated instructions. The writer can learn a single step from a correction and use it inside a longer function. All inference, testing and lesson updates run locally.

## Try the studio

From the repository root with Python 3.12+ and Node 24+ installed, run

```sh
python3 discovery/v30/build.py
```

Open `discovery/v30/dist/SenseLab30-Studio.html` in a recent desktop browser. The first build downloads the pinned Pyodide runtime from npm unless the archive is already in `discovery/work/v29/`. The builder checks the SHA-256 digest and embeds the interpreter, licenses and neural weights in the page. The finished page works offline.

Choose **Bounded loop** and **Write Python**. For `write a loop that terminates at 10, loop should print 1 - 10`, the generated script is

```python
for i in range(1, 11):
    print(i)
```

Studio shows the interpreted bounds and automatically runs the generated loop in offline Python. Change 11 to 10 and select **Check output** to see a mismatch. **Repair loop** checks your draft and can replace it with a passing regeneration. Try `use a while loop to print odd numbers from 9 to -1` or `sum of squares of multiples of 3 from 1 to 18`. Review the interpretation. A successful output check cannot detect a shared misunderstanding of the request.

Open **Generate arithmetic Python from examples** to infer a small function from three to five examples. The default data fit `x * x + 3`. Check additional inputs because different expressions can match the same examples.

Choose **Reason about order**, then **Write Python**. The prompt asks for the sum after squaring each number after keeping positive numbers. Studio displays the planned order and generates Python. Run the tests to check that `[-3,2,4,0]` gives `20`. Squaring first would incorrectly give `29`. Use a single connector throughout a chain of two to six short list instructions. Supported connectors include “then”, “before”, “after”, “followed by” and “preceded by”.

Try **Open website** and **Write Python**. The prompt `write a program that opens google` should produce

```python
import webbrowser

webbrowser.open("https://www.google.com/")
```

Use **Save Python script** to download the draft. Review it before running with desktop Python 3. The offline Studio does not launch a browser or run desktop calls. Try `open https://example.org then wait 7 seconds then open https://www.python.org in a new tab`. Full HTTP and HTTPS URLs are preferable. The writer resolves a small built-in set of site names including Google and checks common suffixes for bare domains. A site name is a value supplied by the catalog, not knowledge learned during training.

Try **Print text** or type `write a program to print hello world` and select **Run Python**. The **Neural copy** label means the writer selected a span of your request and generated a print statement. Check the text before running. Use quotes for ambiguous messages. Try `multiply each value by 7 then keep the first 4 items` with `[[1,2,3,4,5]]` to see it copy new numeric operands. The expected result is `[7,14,21,28]`.

1. Choose **Compose steps**, then **Write Python**. Check the draft and select **Run test**. It should pass three examples, including an empty list.
2. Try **Transfer** before loading the lessons. Then select **Load two trained lessons**, **Transfer**, and **Write Python**. Both drafts should multiply each number by three, keep the first three entries and sum them. Run the tests. The first result is 15.
3. For a correction of your own, choose **Custom score** and generate a draft. Edit the function to return `sum(data) + 2`. Under **Additional tests**, enter `[[[4,1,8]],15]`. Run the tests and select **Teach this correction**. Try “compute a list score from the numbers”. Use **Remove** to forget just that lesson.

Review code before running it. The local interpreter limits time, imports and output. Use it only with trusted short exercises. **Try other drafts & edits** runs generated alternatives automatically. A small test set can accept an incorrect solution.

## First-draft results

Each workflow must produce the expected type and value on all six inputs. The decoder receives only a prompt and the selected model state. These measurements exclude repair. The two optional lessons were chosen after seeing failures in the development set. They are disabled on first load.

| Task set | v29 | v30 without lessons | v30 with two corrections |
| --- | ---: | ---: | ---: |
| [Development workflows](workflows.json) | 3/96 | 96/96 | 96/96 |
| [Different combinations](transfer.json) | 8/96 | 96/96 | 96/96 |
| [Reworded development workflows](holdout.json) | 7/96 | 96/96 | 96/96 |
| [Previously inspected challenge](challenge.json) | 5/96 | 96/96 | 96/96 |
| [Matrix tasks, exact source match](holdout.json) | 36/36 | 36/36 | 36/36 |

The first two sets of 96 sample different prompt strings from the same small vocabulary of 12 list operations and six output operations. Some programs can have equivalent behavior. The second set excludes development prompts, and neither set has been audited for overlap with v29 training. Rewordings reuse the development task semantics. The [matrix check](../v29/transfer.py) compares code to the canonical program instead of executing it. These tests measure a narrow programming skill. The v29 MBPP and HumanEval benchmarks were not rerun. Unfamiliar language is still a major limitation.

The previously inspected challenge improved from 8/96 in the preceding v30 build to 96/96. Related phrases were added during development. Treat this set as a regression check.

### Recurrent evaluation

The [additional test](reasoning_eval.py) compares the same writer with and without the recurrent weights, using no saved lessons. The scores also matched the previous release when tested separately. All six inputs must pass for each workflow.

| [Probe](reasoning.json) | Without recurrent weights | With recurrent weights |
| --- | ---: | ---: |
| Familiar clauses in reverse order using “after” | 4/96 | 96/96 |
| Five-step subset of the row above | 0/24 | 24/24 |
| Held-out wording using “then” | 0/96 | 37/96 |
| Held-out wording in reverse order using “after” | 0/96 | 37/96 |

These author-written probes share the same underlying workflows. Eighteen alternate phrases were set aside before fitting. The evaluator checks exact phrase separation from the instruction and semantic training rows. This does not rule out shared words, related meanings or overlap with earlier base training. The data show that the planner handles predictable order changes more reliably than the encoder handles new descriptions. No general-purpose reasoning benchmark was run.

The [desktop development checks](api_checks.py) cover 15 scripts, four requests to print messages, and 20 requests that should be declined, each with and without starter lessons. All passed. The test checks the generated syntax tree and uses mocked imports to verify call order and arguments without touching desktop resources. These examples include known failures and training-like wording.

### Numeric constraints and example-based synthesis

- [Numeric role training](train_binding.py) uses 608 synthetic contexts and six labels. A small linear classifier uses up to three preceding words. The [constraint parser](constraints.js) combines predictions with explicit range syntax, repeated-value checks, direction and integer bounds. A dash between two integers in a range request indicates a span. Endpoints are inclusive by default. An omitted start normally defaults to 1. Countdown requests can default to an end of 0. Steps must be nonzero.
- The code generator combines a for or while loop, optional filtering, an optional numeric transformation and printing or summing. The reference calculation derives a count and indexes the sequence. The [worker](py-worker.js) compares the complete printed output including newlines. On failure, the generator can try a separate index-based implementation. Only structured drafts auto-run. Edits require an explicit check or repair. A local check allows up to 1,000 iterations and 4,096 printed characters.
- A bounded expression search combines one or two integer inputs, small constants, absolute value, addition, subtraction and multiplication. It keeps one expression per distinct vector of observed results and checks the chosen candidate in Python. It explores up to seven expression nodes with a fixed search budget. This is a symbolic search with no training update.
- [Development checks](constraint_checks.py) passed 120 numeric cases with both code generation strategies, 10 rejection cases and eight synthesized functions. The functions were checked on five examples and three further inputs each. The range cases include 100 seeded combinations. These are narrow checks. General Python synthesis, full natural language understanding and verification of arbitrary scripts remain open problems.

### What changed

- The [semantic encoder](train_semantic.py) reads words with a gated recurrent unit (GRU), pools its hidden states and compares their direction with learned vectors for 17 existing operations and a fallback class. It selects a learned context for the existing code decoder. The [931 training rows](semantic_data.py) include 567 reused examples, 103 extra descriptions, 36 contrasting requests and 225 synthetic variations. The encoder has a fixed vocabulary and can misinterpret constraints.
- A second GRU selects one pending clause per round using adjacent connector identities, previous selections and its hidden state. It trained on 15 order patterns spanning two to four clauses. The parser supplies boundaries and the connector, and a mask prevents selecting a clause twice. It handles simple linear chains. It cannot resolve arbitrary dependencies or mixed instructions. Studio shows the selected order for composed functions.

- [API training](train_api.py) fits a linear classifier over word presence on 1,286 rows including reused instruction data, variations, and unsupported examples. It selects a standard-library signature, the original writer, message handling or abstention. The decoder uses two learned call structures with output slots for the module, callable and validated argument. This is a closed catalog of 12 calls covering browser navigation, delays, directory information, platform details, time and date. A deterministic joiner can link desktop actions. Runtime checks use lexical evidence, confidence thresholds and argument validation. A wrong selection or a missed constraint remains possible. Long prompts can fall back to the original writer.
- The approach draws on [DocPrompting](https://arxiv.org/abs/2207.05987) and [out-of-scope intent evaluation](https://aclanthology.org/D19-1131/). This implementation retrieves a local signature. It has no live documentation search and cannot infer arbitrary new library calls. Python documents the browser behavior in [webbrowser](https://docs.python.org/3/library/webbrowser.html).


- The [training script](train_instruction.py) uses 778 [synthetic examples](instruction_data.py), including examples that should fall back to the original decoder. A three-token convolution predicts one of 28 learned decoding contexts or fallback, and tags words for copying. The existing causal decoder plus a learned output projection emits Python tokens and two extra actions for copying a message or a single unsigned integer. Studio formats copied values and validates edited print statements. No English print pattern or program lookup table is used at inference. Local lessons have priority. The layer handles short requests and can still choose a wrong operation, truncate messages or miss constraints. Fallback can also produce incorrect code.

- [Composition](compose.js) splits explicit instructions at “then”, semicolons or newlines. The extended writer generates each unary function. A deterministic joiner threads the result through simple assignments and returns. Whole-request lessons and matrix prompts retain direct decoding. A failed join falls back to the full prompt. The joiner does not prove type compatibility.
- [Local learning](writer.js) fits a projection against the fixed base model for each corrected function. Routing checks selected terms, numbers and neural similarity. The optional [training script](fit.cjs) supplies two labeled functions for tripling values and keeping the first three elements. The build embeds prompts, learned contexts and weight updates. It does not store these two answers for lookup. Each lesson adds 24,240 projection weights plus context. The underlying checkpoint was not retrained.
- [Test feedback](studio.js) checks up to five supplied examples. The [worker](py-worker.js) stops at the first failing case per draft. Repair checks the current draft first, then requests alternate neural drafts and compositions only on failure, then limited [edits](../v29/revisions.js). It stops at the first candidate passing every example. Training requires an explicit user action after the tests pass. Failed attempts do not silently update weights.
- Studio supports 16 local corrections, individual removal and undo. v30 uses its own browser storage key and leaves v29 lessons untouched. Browser storage limits can restrict persistence. The 303-token vocabulary and 108-token correction limit still apply. Composed programs can exceed the correction limit. The bracket and quote warning is a heuristic.

### Lesson checks

[Development checks](lessons.json) measured exact recall on 16 rewordings, improving from 13 to 16. On a second set, recall improved from 6/8 to 8/8. For similar requests with different requirements, teaching changed 3/16 and 2/8 outputs in v29, and 0/16 and 0/8 in v30. Unchanged answers can still be wrong. These small, author-written checks informed development.

## Reproduce

Use a disposable environment with the supplied checkpoint. The evaluation runs the generated Python subset against fixed inputs. Its restrictions are for testing local drafts and do not provide a security sandbox.

```sh
cd discovery/v30
python3 checks.py
python3 api_checks.py
python3 constraint_checks.py
python3 evaluate.py
python3 holdout.py
python3 challenge.py
python3 reasoning_eval.py
python3 build.py
```

The scripts regenerate the JSON reports. [checks.py](checks.py) also tests the 16-lesson capacity, retention of 40 earlier drafts, composition of learned steps and deferred generation of repair candidates. The original v29 build remains available. Its runtime packager now accepts an optional directory for the newer browser scripts.

To refit the instruction weights from the frozen checkpoint, use Python 3.11 with PyTorch 2.6.0 and NumPy 2.2.6 in a separate environment. Run `python train_instruction.py`, `python train_api.py`, `python train_semantic.py` and `python train_binding.py` in this directory, then rerun the checks and build. The packaged [instruction weights](instruction.json), [API weights](api.json), [recurrent weights](semantic.json) and [numeric role weights](binding.json) contain the fitted layers. Training dependencies are unnecessary for inference.
