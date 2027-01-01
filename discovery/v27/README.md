# SenseLab 27 · Understanding different ways to ask for the same program

**Jijo John** · [jijojohn.me](https://jijojohn.me)

SenseLab 27 adds a trained English encoder in front of the [SenseLab 26 Python writer](../v26/README.md). On the last 16 prompts written after training, the previous writer declined all 16. With the encoder it passed 13 and declined three. These are small, author-written tests of list and text workflows. They do not measure general programming intelligence.

## Try it

Open **SenseLab27.html** in desktop Chrome. Choose **Workflow 25M** to isolate this model. Click **Write Python** and read **How I understood your request**. Review the code, then choose **Run example**. The first example sums entries above 5 in `[2,5,8,11]` and returns 19. Change “above 5” to “at least 5”, enter `[[2,5,8,11]]` as the arguments and enter `24` as the expected result. Including the boundary value changes the answer.

Link two to sixteen short steps using “then”, semicolons or new lines. Start with an input step and end with the desired result. Automatic mode tries the workflow writer for three or more steps separated by “then”, semicolons or new lines. It can use earlier writers for other requests or when the workflow writer declines. Check the heading above each result. The tests below isolate the workflow path unless stated otherwise.

- Start with the numbers then add 13 to each then keep numbers above 13 then total the results
- Trim spaces from every word then convert them to uppercase then join them with commas
- Take the numbers as input then keep numbers less than 5 then find the sum

## What the networks do

1. A parser separates steps and preserves one signed integer or single character per step in a literal slot.
2. A 128-dimensional encoder learns from words, adjacent word pairs and character trigrams. Each output position predicts an English word or a stop symbol. A contrastive training loss draws equivalent phrasings together and explicitly penalizes confusion between related opposites, including first and last. The training centers are discarded at export.
3. The predicted sentence must match one of 66 supported English instructions. The validator can reject a prediction but cannot replace it. Additional checks cover unknown vocabulary, slot mismatches, some negations and conflicting directions. See [guard.py](guard.py). These checks are incomplete and can reject valid wording.
4. The existing 25,128,574-parameter connected Transformer generates Python tokens from each accepted instruction. Its learned parameters are frozen. It predicts the header, statements, punctuation, indentation and return statement. The host restores literals and joins the spans. The browser displays the interpreted steps. No external language model or stored Python answer is needed at inference.

The encoder uses 2,825 features and 172 output logits across word positions, with 383,616 exported network weights. Training includes 3,278 distinct instruction strings generated from [phrase families](phrases.txt), earlier variants, polite prefixes, inflections and spelling perturbations. These examples all describe variations on 66 operations. The training script checks coverage against the v26 generator. It never loads the evaluation prompts.

## Results

| Test | v26 | v27 | What changed |
| --- | ---: | ---: | --- |
| Original five-step regressions | 16/16 | 16/16 | No loss |
| New combinations from the v26 study | 128/128 | 128/128 | No loss |
| Independent variations from the v26 study | 24/24 | 24/24 | No loss |
| Reworded v26 prompts | 6/24 | 24/24 | Known development failures |
| Twelve pairs of contrasting prompts | 0/24 | 24/24 | The first encoder passed 20/24 before revision |
| Final 16 prompts written after freezing weights | 0/16 | 13/16 | Three abstentions |

The original 24 rewordings use just four patterns with different constants. Thirteen of their 17 distinct normalized clauses occur in training. None of the 48 distinct clauses in the contrasting pairs occurs verbatim in training. After inspecting the four failures from the first pass, I expanded inflection and whitespace coverage and added rejection checks. Those pairs therefore count as development data. The last evaluation uses 40 distinct normalized clauses, two of which occur in training. Each full prompt contains an unseen clause. No additional weight fitting used those results.

Each final prompt is checked against seven inputs, including empty collections. The three abstentions involved summing the remaining values, preserving the order of distinct elements, and joining filtered words. No broader ability to infer arbitrary new algorithms follows from these scores. This is a paired system comparison. There is no separate causal estimate for contrastive loss, data augmentation or rejection rules.

[Final 16 paired predictions](blind.json) · [Workflow outputs and checks](results.json) · [Paired baseline](baseline.json) · [First development pass](development.json)

### Broader coding benchmark

The [500-task MBPP run](benchmark.json) passed 51/500 using the browser in Automatic mode and the v22 text-only protocol. The judge binds the submitted function name to the test entry point. This is a custom protocol. All 500 draft hashes matched v25. The [overlap check](overlap.json) found 342 exact matches to earlier training outputs, including all 51 passes. None of the 500 prompts met the Automatic three-step routing condition, so this measures the broader product and provides no evidence of transfer to new algorithms. The final page adds a warning when automatic workflow generation falls back and stops on rejected negative or conflicting instructions. Those changes are confined to the workflow route.

## Research behind the design

- [Dual paraphrasing for two-stage semantic parsing](https://aclanthology.org/2020.acl-main.608/) motivated the intermediate English representation.
- [SimCSE](https://arxiv.org/abs/2104.08821) motivated the contrastive objective. This implementation uses supervised operation centers and manually defined contrasts.
- [ReCode](https://arxiv.org/abs/2212.10264) motivated execution checks after wording changes. This release uses local exercises.
- [Magicoder](https://arxiv.org/abs/2312.02120) and [DeepSeek-Coder-V2](https://arxiv.org/abs/2406.11931) illustrate the much broader training data used for general code generation. The released writer and language layer use SenseLab weights.

## Reproduce

Keep discovery/v21 through discovery/v27 together. Use Python 3.12, Node.js and npm. The execution judge needs a disposable Linux environment with libseccomp. The v22 harness runs generated programs in restricted subprocesses. Keep sensitive data and credentials out of the environment. Review generated code before running it outside the judge.

```sh
cd discovery/v27
python -m pip install numpy==2.3.5 torch==2.6.0 playwright==1.62.0 scikit-learn==1.8.0
python -m unittest -v
python generate27.py 'Start with the numbers then add 13 to each then keep numbers above 13 then total the results' --explain
python train27.py --output repeat.json
cmp repeat.json encoder.json
```

Training uses CPU, seed 2719 and 400 updates. Numeric kernels can change the serialized values on other systems. Use a separate working copy to replace the shipped encoder and reports. The evaluation commands below write local reports. For efficiency they decode identical normalized steps once per evaluation group. During interactive use, each step is generated directly.

```sh
python assess27.py --previous
python assess27.py
python blind.py
cd ../v22
npm ci --ignore-scripts
cd ../v27
python build27.py ../dist
python -m playwright install chromium
node parity27.cjs ../dist/SenseLab27.html
python browser27.py ../dist/SenseLab27.html
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl -o ../dist/mbpp.jsonl
python general.py ../dist/mbpp.jsonl ../dist/SenseLab27.html
python overlap27.py
```

Set CHROMIUM to a local executable if needed. The parity test checks English interpretations on 232 prompts against saved Python results. The offline browser test separately checks Python generation on four prompts in a mobile viewport, runs two examples, and checks an unsupported negative instruction. For data provenance and applicable license notices see [the v25 data notes](../v25/DATA.md) and the offline page.
