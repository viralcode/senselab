# Story writer

**Jijo John** · [jijojohn.me](https://jijojohn.me) · Sense Lab 09

Continue an English story in a browser or from the command line. A six-block Transformer handles the text. A separate planner uses eight related experiences to estimate which topics might come next. See [results, limits and examples](RESULTS.md).

## Try it

Open [index.html](index.html) in a downloaded checkout with its sibling scripts present, or serve the repository locally with `python3 -m http.server 8080 --bind 127.0.0.1` and visit [Story writer](http://127.0.0.1:8080/story/). A file preview that disables JavaScript cannot run the model. Build a portable page using `python3 build.py Story.html` in this directory. Generation runs on your device with no network access.

- Start with a scene or character. The combined opening and personal note can contain up to 127 subword tokens. The context window holds 256 tokens including the beginning marker and generated text.
- Leave the seed unchanged and turn off **Review two drafts** to compare single generations with and without memory. Even a small change can alter later context. The counter measures raw top-token changes on the sampled path before repetition penalties, including any hidden tail.
- **Memory activity** displays six predicted topic tokens, then the eight source IDs, candidate topics and positive vote weights. A weight is not a probability. If the prompt has no recognized content token, no topic bias is applied.
- **Personal memory** prepends one editable note to the input, even if the panel is closed. Saving uses browser local storage when available. Forget removes the stored note. Browser settings and local file support affect persistence. No training runs in the browser. The connected memory switch controls the planner only.
- **Review two drafts** generates two candidates with adjacent seeds and selects the higher scoring one. The score rewards matching opening and planned topics, penalizes repeated four-word phrases, uneven quotes and very short continuations, and rewards a sentence ending. The reader can choose the other draft. This is a heuristic pass without factual verification or a learned critic.

Node.js 24 needs no npm packages. Run from this directory.

~~~sh
node generate.cjs "Lily found a little bird with a broken wing." --seed 17 --review --json
node generate.cjs "When the sun rose over the mountains" --limit 96
node generate.cjs "When the sun rose over the mountains" --limit 96 --off
node test.cjs
~~~

The first samples contained invented spellings. After inspecting them, we added a decoding constraint built from 7,805 lowercase alphabetic forms appearing at least five times in the tokenized training set. It also permits words in the opening. It checks possible prefixes and boundaries, treating apostrophes as separators. It can restrict valid words and still allow mistakes, including names used as adjectives. The network weights and all likelihood comparisons are unchanged. Pass `--unfiltered` to skip the word constraint. Compare [earlier outputs](unfiltered.json) with [current outputs](samples.json).

The default temperature is 0.76, with up to 40 candidates and a 0.94 cumulative cutoff within that set. Generation penalizes repeated four-token sequences and immediate duplicates. It can stop on the end token or near the budget at a sentence boundary. When possible the display drops a final incomplete sentence. These rules and the review score are excluded from likelihood evaluation.

## What was trained

**Data.** The source is [TinyStories V2 GPT4](https://huggingface.co/datasets/roneneldan/TinyStories), synthetic English stories by Ronen Eldan and Yuanzhi Li ([paper](https://arxiv.org/abs/2305.07759), CDLA-Sharing-1.0). [prepare.py](prepare.py) downloads the exact file prefix, validation file, model and tokenizer and checks SHA-256 digests. We discard boundary fragments, normalize quotes, convert to ASCII, retain case and punctuation, standardize whitespace, select complete-looking stories 300 to 1,500 characters long and deduplicate by lowercased letters. Validation is reserved first. We take the first 100,000 eligible training stories (14,883,555 whitespace-separated words) and 2,000 validation stories. The planner uses the training set. The first 256 validation stories serve development and the remaining 1,744 serve evaluation. Pretraining exposure is unknown. Similar stories and shared phrases can remain. The same corpus family was used in pretraining, so these results measure a narrow domain.

**Text model.** We initialized from Andrej Karpathy's [stories15M.bin](https://huggingface.co/karpathy/tinyllamas) and the [llama2.c tokenizer](https://github.com/karpathy/llama2.c) ([MIT notice](MIT-tinyllamas.txt)). This is a new model branch and does not inherit the earlier LSTM's weights. We retained ASCII pieces ranked on the first 20,000 training stories, reduced the tied vocabulary from 32,000 to 4,096 entries and applied pair merges within word and punctuation groups. The reduced Transformer contains 7,155,360 parameters. Its first five blocks and embeddings stayed fixed. We updated 996,192 parameters in block six and the final RMS normalization using AdamW, seed 514, 768 batches of 16 distinct stories sampled without replacement, up to 192 prediction targets each. [Training log](tune.log) records cumulative training loss and short checks on the first 64 development stories. The architecture uses six heads, width 288, rotary position encodings and a gated feed-forward layer of width 768.

**Experience networks.** Each training story has one slot with four key topics from its first 48 tokens and six candidate topics from the next 128. We train at two cuts (20 and 48) to forecast up to eight salient token types over the following 128 tokens. Content terms come from a filtered vocabulary of 1,536 pieces, including some partial words. Features favor rarer and repeated terms. Principal components of the pretrained embeddings provide 32 semantic coordinates. The router compares a bounded set of inverted-index candidates and an evenly spaced background sample using cosine similarity plus 0.33 per common key. The eight highest scoring stories vote. A story cannot retrieve itself during training.

Each selected network receives semantic similarity, lexical overlap, candidate overlap with the query and agreement with other votes. A shared four-unit tanh network has 24 local offsets per experience, including its readout. Each readout uses 65% of its own hidden vector and 35% of the group average, including itself. A softplus vote adds mass in logit space to its candidate topics. A frequency prior, shared semantic projection and query-copy term supply other evidence. Four passes of cross-entropy training propagate gradients across the eight networks through the mean. AdamW updates shared parameters and sparse SGD updates local offsets. Of 100,000 slots, 70,947 were routed during training. The rest retain zero local offsets. [Gradient checks](checks.log) isolate the cross-network path. The isolated control received the same training with mixing disabled.

The planner has 2,449,210 parameters including inactive slots. A plan is made once per prompt and held fixed. The generator adds the scaled topic logit minus its frequency prior, clipped before scaling to the range [-2, 4], to each corresponding token logit. [evaluate.py](evaluate.py) selects a positive scale on the development set and reports the zero setting separately. Planner gradients never update the Transformer. The plan is a prediction of likely topic tokens, not an ordered plot. Generic questions, factual reasoning, continuity of detail and reliable endings remain limitations.

## Reproduce

Use Python 3.12, Node.js 24, a Unix shell, a few GB of available RAM, network access for initial inputs and about 2 GB free beyond the Python environment. Raw texts and intermediate arrays stay under the ignored work directory. The browser model, full-precision trainable modules, source digests, per-story evaluation losses and example outputs are included.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
bash audit.sh
~~~

The audit reconstructs tokens, routes and saved parameters, checks held-out losses against [metrics.json](metrics.json), and compares JavaScript inference with PyTorch. For retraining, run `bash train.sh` in a fresh checkout. The script overwrites model and report artifacts. Use `python recall.py && node recall.cjs` for the color probe after preparing inputs. Use `node samples.cjs` to regenerate [samples.json](samples.json). The training log times vary across machines. CPU libraries, floating-point differences and PCA can affect subsequent retraining.

[weights.js](weights.js) includes row-wise int8 matrices with float scales, vectors, vocabulary, reduced embeddings, keys and future topics. [trained.npz](trained.npz) holds the updated Transformer block and normalization plus both planners before quantization. The remaining frozen layers are recovered from the checksum-verified initialization. No user prompts or saved browser notes are in these files.
