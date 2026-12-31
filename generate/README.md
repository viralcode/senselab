# Word by word

**Jijo John** · [jijojohn.me](https://jijojohn.me) · Sense Lab 08

This experiment turns a prompt into new text, one word at a time. A small LSTM language model proposes a distribution. Up to eight passage networks read the recent context, exchange signals and vote on the next word. The sampled word becomes part of the next input.

The model is trained from scratch on English translations, poetry, retellings and commentaries. It can imitate their phrasing, mix unrelated ideas and repeat familiar wording. It has no instruction training, fact checker, conversation history or general question-answering capability. Treat all completions as generated text. Verify quotations independently.

## Try it

From a downloaded checkout, open [index.html](index.html) in a browser with its sibling files in place. GitHub's file view displays the source. To serve the page locally, run these commands from the repository root.

~~~sh
cd generate
python3 -m http.server 8080 --bind 127.0.0.1
~~~

Visit [the generator](http://127.0.0.1:8080/). Type 1 to 63 English words. Click Generate, then select any generated word to compare its probability before and after the memory votes. Memory percentages indicate a contribution to the total distribution. A network can vote for a different word from the sampled one. The number following a source title is a zero-based row in the [passage corpus](../readings/).

Use the same seed with and without memories to compare two runs. After the first differing word, further predictions also have different contexts. For a controlled per-word comparison, use the probabilities displayed for the same prefix. Inference runs locally. No API key or model download is needed after the files are present.

The same engine works from Node.js 24 without npm dependencies. The commands below run in this directory.

~~~sh
node generate.cjs "When the light of the sun" --words 24 --seed 17
node generate.cjs "When the light of the sun" --words 24 --seed 17 --no-memory
node generate.cjs "The wise man" --words 12 --temperature 0 --trace
node test.cjs
python3 build_demo.py
~~~

The last command builds a self-contained HTML file. The shared model data are about 35 MB encoded. A local preview app that disables JavaScript cannot run the generator.

## Data and method

The [previous study](../readings/README.md) contains the normalized corpus, edition credits, source hashes, and text ranges. We retained its exact block split. A window contains 64 words. We train on 57,816 windows and hold out 14,480, with no recurrent state across window boundaries. Each position from word 2 through word 64 is predicted from the preceding words. This gives 3,642,408 training predictions per pass and 912,240 held-out predictions. The model sees no punctuation or capitalization. The 12,287 most frequent training words and one unknown token define the vocabulary. Rare words are collapsed when scoring, including 19,499 held-out targets. Generation suppresses the unknown token.

### Shared language model

A 128-dimensional embedding feeds a single 192-unit LSTM. The normalized distribution has 512 direct entries plus 92 groups of 128 less common words each. The probability of a tail word equals the probability of its group times the word probability inside that group. The group classifiers share a projection to 64 dimensions. The model uses dropout 0.18, batches of 96 windows, AdamW and gradient clipping. Five epochs use learning rates 0.004, 0.004, 0.003, 0.002 and 0.0015. The seed is 181. The word model has 2,714,524 trainable parameters. Passage gates add 1,850,145 for a total of 4,564,669.

### Connected memories

Each training window owns an independent 7-input tanh network with two active units for the first pass and four subsequently. Each network has 32 offsets added to shared weights. Its job is to estimate how much to trust a continuation suggested by its passage. The language model can supply words that no retrieved passage suggests.

The index uses only training windows. Find the longest two-to-five-word suffix match with a known following word. For each suffix length, probe at most 32 evenly spaced positions in suffix-array order and keep up to eight distinct passages. During memory training, exclude the query's own passage from the voters. The raw range size is measured before this exclusion. Features encode a constant, match length, log range size, peer agreement on the suggested word, proposed word's log frequency rank, nearby word overlap and the current word's log rank. See [neighbors.cpp](neighbors.cpp) for the exact rounding. The query's next word is used as a target only. The routing is a sparse context-dependent graph, rebuilt at every step. Of 57,816 allocated local networks, 57,810 were retrieved at least once in memory training.

For each active network, mix 65% of its hidden vector with 35% of the mean hidden vector, including itself. A local readout plus shared bias gives a clipped log weight. Exponentiate and divide by the number of active voters to get each positive weight a. For word w the next-word probability is

~~~text
P(w) = [P_base(w) + sum of a for voters proposing w] / [1 + sum of all a]
~~~

With zero matches this returns the language model distribution. Gradients of the negative log likelihood pass through the shared normalizer, each local readout, the peer mean and hidden units. [verify.py](verify.py) separately differentiates one vote through its owner, neighbor and an unrelated network. It also checks the efficient target likelihood against the full vocabulary.

Training is staged. The first-epoch language model provides fixed probabilities to train the memory gates while the recurrent model continues learning. The gate objective has no gradient into the LSTM. The released generator combines the frozen gates with the fifth-epoch LSTM. The gate training uses three passes, seed 790, batch size 4,096, Adam at 0.02 for the shared parameters and sparse SGD at 0.045 on the summed gradients for the individual offsets. Training and held-out positions with no matches do not contribute a gate gradient.

### Decoding

Generation samples from the top 32 allowed words at a default temperature of 0.72. Temperature zero selects the highest allowed score. Immediate repetitions, repeated trigrams and unknown output are suppressed. Recent words outside the 45 highest ranks receive a 0.38 factor. A guard blocks a ninth consecutive known word matching a single indexed training window. It cannot catch excerpts that cross windows, matches containing unknowns, external texts or paraphrases. These decoding choices affect output only. Evaluation and probability displays use the unfiltered distribution.

## Evaluation

See [sample completions](samples.json), [results](RESULTS.md), [per-work metrics](metrics.json), [paired comparisons](comparison.log), [per-window scores](scores.npz) and the [test fixtures](fixtures.json). We evaluate log likelihood at all positions and top-one accuracy specifically after 32 words in each held-out window. Perplexity is the exponential of mean negative log likelihood. Lower is better. Comparisons are paired on the same targets. The decoding guard and sampler do not enter the metric.

On this split, adding connected memories reduced perplexity from 101.511 to 86.464 (14.82%). Isolated memories already reached 86.639. Exchanging hidden signals improved on that result by 0.20%. Most of the gain was available without peer exchange. These measurements assess next-word prediction, not the quality of longer passages.

There is one training seed per component. The earlier three-epoch checkpoint was inspected during development. This is an exploratory study. Shared phrasing across editions, the dominance of the Mahabharata, short contexts, the limited vocabulary and an in-domain split limit generalization. No human evaluation of coherence has been performed. The earlier 16-choice results cannot be compared directly to the next-word results.

## Reproduce

Use a fresh checkout with Python 3.12, a C++17 compiler, Node.js 24 and several GB of free RAM. The reference run used Linux and CPU PyTorch 2.6.0. From this folder run

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
bash audit.sh
~~~

The audit rebuilds training tokens and retrieval routes, unpacks the delivered model, runs derivative and JavaScript checks, and recomputes the aggregate results. It uses the bundled corpus and checkpoints. Numerical variation across machines is possible. To retrain and regenerate the outputs run `bash run.sh` in a separate checkout. Training overwrites files in this directory.

- [checkpoint.js](checkpoint.js) contains the complete fifth-epoch word model, combined passage parameters, token index inputs, source groups and vocabulary. Run `python pack.py --unpack` after preparing the tokens to recover NumPy weights.
- [calibration.npz](calibration.npz) stores the first-epoch LSTM used to fit the gates. [controls.npz](controls.npz) stores separate parameters for the linked, isolated and shared controls. The shared control has no local offsets.
- [train.log](train.log), [memory.log](memory.log) and [routes.log](routes.log) record training progress and retrieval coverage. [engine.js](engine.js) runs the browser and Node models using the same learned arrays. [test.cjs](test.cjs) verifies reference probabilities, retrieved positions, fallback and copy filtering.
- Temporary lookup tables, native objects, environments and redundant unpacked arrays are excluded. No external model provider, pretrained weights or private training data are used.
