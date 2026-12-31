# Experience Graph 2

Architecture and concept by **Jijo John**. A local experiment in growth, reciprocal backpropagation and combining evidence across experiences.

## Open it

Open **ExperienceGraph.html** in a recent browser. It is a complete offline application. The HTML file runs on its own. The JavaScript source, tests and example models in this folder are for development.

1. The Fleet dispatch model opens with **Kestrel to Harbor**. No stored experience contains that input. Other examples associate Kestrel with Drone and Harbor with East. The model predicts the previously unseen combination.
2. Select **View contributions** to see which networks provided evidence and compare the model scores before and after temporary updates.
3. Select **05** on the map. It shares Harbor with 04 and Merlin with 06. Expand **Simulate one training step**. Only 05 supplies the error. Compare the loss for each affected example before and after updating the copy. A lower loss indicates a closer fit to the stored answer. Select 04 to check the reverse direction.
4. Ask **Kestrel to Tokyo**. The model has no Tokyo evidence and should hold back. Select **Teach answer** and enter **Drone | Central**. Then try **Atlas to Tokyo**. Add another Tokyo example if the model needs more evidence.
5. Switch to **Support desk** for a single-label example, or **Tiny language** for a three-example composition test. Choose **New model** to start empty.

The map connects examples that share retained words. Node numbers match the table. Small dots around a node show its hidden neurons in maps of fewer than 25 networks. The highlighted words are normalized input features.

### Your own task

For a support inbox, teach multiple messages per category. Start with distinct nouns or short phrases. For a multipart answer, separate independent parts with a vertical bar. Each part has a separate output distribution. Every lesson must have the same number of answer parts. Correct a lesson by teaching the same input and a revised answer. Forget a lesson through **Inspect**. These two operations rebuild from the remaining examples so the superseded record does not remain in the weights.

Models store raw texts and weights locally. This app has no service backend. When local storage is full, blocked or changed by another tab, save your active model using **Export** before closing. Local browser storage for a downloaded file can depend on its path and browser. Keep exported backups. **Open** reads one model JSON and creates an independent copy. A preview panel on a phone may not run scripts. Use a browser or serve this directory locally from a computer.

## Use it from code

Node.js 20+ requires no npm packages. See CLI.md for batch imports and file operations. In a JavaScript program in this folder, use the following.

```js
const {ExperienceGraph} = require('./engine.js');
const graph = new ExperienceGraph({seed:17});
graph.teach('dax mip','Red | Circle');
graph.teach('kiv tov','Blue | Triangle');
graph.teach('dax tov','Red | Triangle');
const reply = graph.ask('kiv mip');
console.log(reply.abstain ? reply.reason : reply.answer);
console.log(graph.probe(3).impacts);
const resumed = ExperienceGraph.fromJSON(JSON.parse(JSON.stringify(graph)));
console.log(resumed.info());
```

Always check **abstain**. The JavaScript and CLI JSON interfaces include a best guess even when the app withholds it. **confidence** is the weakest answer part's top softmax score. It is uncalibrated.

## How learning works

**Representation.** Each distinct situation gets a small neural network. A local one-hot word index selects a row of a learned matrix W. The network applies tanh, then a learned output matrix V. A network shares V across its terms. Distinct networks own distinct W and V. New answer classes add rows to each V. A normalizer lowercases text, removes common English function words where possible and uses light suffix rules. Retained terms are a set. There is no pretrained model.

**Connections.** A term automatically connects all experiences containing it. This is an explicit candidate selection rule, so the system cannot discover every semantic relation or recognize arbitrary synonyms. Within the group, softmax gates learn how much each network contributes for that term. A query combines these messages with mild inverse document-frequency weighting. The graph drawing shows the shared terms, not the magnitudes of learned gates.

**Internal and reciprocal feedback.** Each experience supplies a cross-entropy error for each answer part. A zero reference logit also supports learning with a single label. Backpropagation differentiates the joint prediction through all participating gates and into each network's V and W. For an isolated loss, unrelated networks receive no direct gradient. Normal training also replays the other stored lessons, so those networks may still change from their own errors. A shared term can transfer feedback in both directions. This is a differentiable group calculation, not an infinitely recurrent loop.

**Growth.** Each network begins with four hidden units. At 1, 4, 9 and 16 neighboring experiences it grows by two units, up to twelve. New columns of V start at zero. The growth schedule is an engineering choice. Each arrival runs 32 full replay steps for up to ten examples, then 20 per arrival. For educational scale each model holds 80 experiences, up to 48 retained terms per situation, 320 input characters and 80 output characters with up to five parts.

**Combining parts.** An explicit inductive rule looks for two lessons in which exactly one retained word and one answer part changed. If all such comparisons assign the changed word to one part, the engine restricts it to that part and adds a term-level training signal. If evidence is mixed, that restriction is lifted. This assumption can be wrong. Scores are produced by the trained networks. With one output part, this additional rule is inactive.

**Answering.** The default uses a temporary weight copy and five gradient steps on the original labels of related experiences. Words also in the question receive extra emphasis by scaling other features by 0.45. Only directly activated networks can update in this phase. They are not asked to match their own guess. Every query starts from the saved model. Turn off replay in the UI or pass `{adapt:false}` as the second argument to ask for a frozen prediction. Contributions sum the differences in logits between the first and second ranked labels across outputs. They measure signed evidence, not causal certainty. If only one label exists, the reference is zero.

**Limits.** This is a supervised predictor of short labels. It can combine already taught answer parts. It does not generate free-form answers or infer arbitrary facts. Word order, negation, paraphrases, contradictory lessons and small sample sizes can all mislead it. Abstention rules catch missing evidence, some conflicting roles, weak or unstable preferences and selected unfamiliar negative words. They cannot guarantee correctness. This is an experimental implementation for low-stakes tasks.

## Reproduce the tests

```sh
node --test engine-test.js
node cli-test.js
node benchmark.js
node benchmark.js --json
node build.js
```

The last command rebuilds the standalone HTML and model examples from engine.js, examples.js, app.js and index.template.html. Each example has an importable checkpoint (.json) and a training list (.jsonl). See results/ for the test summary and per-query predictions.

### Held-out comparisons

Two synthetic English tasks were written before scoring the engine. Three seeds change weights and presentation order, reusing the same 16 held-out questions per task. Each question counts once per run. An abstention counts as a miss. Core tests use 20 support examples and 24 rover commands. Rover labels are whole classes, with no vertical-bar split, so the multipart rule cannot solve that benchmark. All target labels were represented during training.

| Variant | Support | Rover |
|---|---:|---:|
| Reciprocal learning plus question-time replay | 93.8% | 100% |
| Same training with frozen prediction | 91.7% | 100% |
| Peer W and V gradients blocked, gates trainable | 91.7% | 100% |
| Independent training with pooling at prediction | 91.7% | 87.5% |
| TF-IDF nearest example | 93.8% | 50% |

The full system made 15 correct support predictions and declined one per run. The simple baseline guessed one incorrectly. Disabling peer gradients tied the full system on the rover task. The small sample, repeated questions and manually chosen thresholds limit claims about generalization. These checks validate the mechanism and illustrate a use. They do not establish a general advantage over simpler learners.
