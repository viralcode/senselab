# Story memory

**Jijo John** · [jijojohn.me](https://jijojohn.me) · Sense Lab 10

A revised [Story writer](../README.md) with a repaired subword tokenizer, a refitted Transformer and an experimental color memory. [Read the measurements](RESULTS.md) or [inspect the continuations](samples.json).

## Try it locally

From a downloaded repository, open [index.html](index.html) in a modern browser or serve the repository with `python3 -m http.server 8080 --bind 127.0.0.1` and visit [the demo](http://127.0.0.1:8080/story/next/). In this folder, `python build.py StoryMemory.html` builds an offline single-file edition. The browser runs the model locally. Personal memory can save a short text note in browser storage. The story and graph states are recomputed from the input at each run.

Try this opening with seed 17 and review disabled.

> Mia had a green kite. Leo had a red kite. Mia gave her kite to Noah. Noah's kite was

Select **Continue story**. The tracking panel shows the predicted color and which events changed memory. Turn off **Track ownership** and repeat. **Story topics** separately controls the earlier eight-story planner. The first-token probability readout compares the two distributions on the same prefix, before lexical checks, temperature, repetition penalties or sampling. For a direct read, end with “What color is Noah's kite?” The panel answers immediately, even before generation. An unknown result means any written continuation is a guess.

Run from this directory with Node.js 24 and no npm dependencies.

~~~sh
node generate.cjs "Uma had a blue car. Uma handed Ben the car. Ben's car was" --json
node generate.cjs "Uma had a blue car. Uma handed Ben the car. Ben's car was" --no-facts
node generate.cjs "Uma had a blue car. Uma handed Ben the car. What color is Ben's car?" --ask
node probe.cjs
node compare.cjs
node stress.cjs
node samples.cjs
~~~

## What changed

**The text model.** The old 4,096-piece vocabulary included some pieces that could never be formed after intermediate merges had been removed. The revised tokenizer restores 3,329 intermediate merge ranks and falls back to retained component IDs whenever an intermediate result has no embedding. For instance, the earlier three pieces for “ broken” become one. Token IDs, dimensions and the topic index remain compatible. We reinitialized from the [original checkpoint](https://huggingface.co/karpathy/tinyllamas) with the same reduced vocabulary, froze the lower five blocks and embeddings and refit the last block and final normalization on 4,096 previously selected TinyStories training stories. The optimizer is AdamW with learning rate 0.000018 and gradient norm cap 1. We sampled without replacement using seed 514. Batches have sixteen stories with up to 160 next-token targets per story. Development loss selected step 256 from steps 0, 64, 128 and 256. The deployed matrices use row-wise int8 quantization. See [refit log](refit.log), [data and license notes](../README.md) and the [MIT notice](../MIT-tinyllamas.txt).

**The ownership graph.** There is a state distribution over 16 colors plus unknown for each person and object. Each slot runs a shared 91-input, 32-hidden-unit tanh network. Four softmax weights mix the previous local state, unknown, the current color, and the previous state of another named person for the same object. All updates for an event are simultaneous. Sender information can therefore reach the recipient even when the sender's state clears. Training propagates gradients through these edges and through the sequence. The graph and writer are trained separately. This graph uses shared parameters across slots, unlike the earlier per-story offsets.

**Where the rules enter.** [events.js](events.js) extracts lexical cues, mention positions, noun overlap and colors. [binding.js](binding.js) recognizes a narrow set of possessive questions or sentence endings and proposes keys from capitalized English names. It skips questions as events. These parser rules, the palette and the possible state transitions are designed in advance. The network learns the transition weights from state labels. At inference the graph is rebuilt for the queried object. A known value with mass at least 0.85 activates [the decoder adjustment](upgrade.js). It mixes a point mass on that color with the Transformer distribution, giving the color 0.985 times its graph confidence as mixture weight. Multiple pieces are boosted in order until the sample diverges. This is strong steering. The original Transformer has not acquired a general ability to maintain facts.

**Training.** [data.cjs](data.cjs) creates 60,000 deterministic eight-event scenarios with four people and two objects. Each step supervises all eight slots. [train.py](train.py) learns from the resulting 480,000 events for five passes using AdamW, alongside a second network with cross-person messages replaced by unknown. Training and evaluation use simulated situations and overlapping phrase patterns. [Examples](examples.json) and the generator are included. The 16-color palette, exact word matching and a single value per key restrict the domain. Pronouns, swaps, passives, multiple objects in one clause and descriptions of possible events can fail. A later sentence may contradict the initial answer.

## Reproduce

Use the [parent environment](../requirements.txt) with Python 3.12, CPU PyTorch 2.6.0, NumPy 2.3.5, Node.js 24 and a Unix shell. In a separate checkout run `bash run.sh` here. The script calls the parent checksum-verified data preparation, rewrites model files, repeats both training procedures, scores the models, regenerates examples and builds the offline file in work/. It needs network access to recover the parent data and initialization. The raw source text and generated arrays remain in ignored working directories. Browser inference and the Node tests use only committed files, including the shared assets in the parent directory. The two archived development results in [first-run.json](first-run.json) and [before-name-fix.json](before-name-fix.json) describe prior iterations and are not regenerated by this script.
