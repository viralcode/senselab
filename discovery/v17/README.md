# SenseLab 17 | Reading room

**Jijo John** · [jijojohn.me](https://jijojohn.me) · [Measured results](RESULTS.md) · [Edition manifest](../../readings/sources.json)

The reading room searches 186,958 English passages from 66 work groups, about 12 million normalized words. It accepts typed prompts and pictures or recordings of single topic words. The offline file includes two fine-tuned transformers for short factual questions. For a comparison it shows excerpts from each requested text. All inference runs locally.

- [Training results and limitations](RESULTS.md)
- [Original 22 collections](../../readings/sources.json) and [53 additional editions in 44 groups](books.json)
- [Quick start](START.txt)

## Run locally

From the repository root with Python 3.12, build the standalone HTML using just the standard library.

```sh
python3.12 discovery/v17/build.py SenseLab17.html
```

Open SenseLab17.html in a modern browser. The index.html file is a template. The HTML includes the passage index, weights and example inputs. No server is needed. It uses DecompressionStream and runs locally. Opening an edition link visits its external source.

For optional MiniLM reranking, FLAN-T5 answer checks and short quotation generation, run the following command.

```sh
python3.12 discovery/v17/start.py
```

The desktop launcher installs dependencies in an isolated environment, downloads approximately 385 MiB of verified model assets and opens a loopback service on port 8160. See [START.txt](START.txt). Linux with Python 3.12 was used for testing. The package supports Python 3.11 and 3.12. A fresh installation on Windows or macOS was not tested.

## Prompts and inputs

- Ask “Who baptized Jesus in the Jordan?” and select World English Bible. The browser uses the fine-tuned BERT reader on the six highest-ranked windows. It either identifies a short phrase with a citation or leaves the passages for manual review. The output is a hypothesis. A high model score can still accompany an incorrect answer.

- Ask “What does the Bhagavad Gita say about duty?” or “Compare mercy in the Bible and the Quran”. Comparisons show the source of each excerpt and describe wording cues when available. The reader withholds a comparison if a requested work lacks a short excerpt covering the topic. A follow-up about “both religions” reuses the works from the previous search when available. Follow up with “What about the Dhammapada?” to reuse the last topic in this tab.
- Enter a Bible reference such as “John 3:16”. This deterministic lookup returns the surrounding windows. It bypasses neural scoring. The ambiguous term “ark” has an explicit vocabulary clarification because the World English Bible calls the flood vessel a ship.
- Expand the example panel. Play a sound or inspect a printed word. Select **Use audio** or **Use image**, then search. Attachments contribute a learned vector and a recognized word. Their file names are ignored. Each input under 5 MB can contain one of 32 English words. Use a short clip under six seconds or a high-contrast print crop. Wrong or out-of-set inputs can receive high scores. The browser blocks low scores and disagreements between recognized image and speech labels.
- Desktop mode also offers **Ask the local reader**. For comparisons it ranks short, topic-bearing spans by source. For factual prompts it checks generated candidates against a displayed passage and ranks their surrounding context. A second occurrence is required for questions starting with “who”. **Generate short extract** uses a separate trained adapter and checks its output against the selected window. These checks establish textual occurrence only. Always check meaning, translation and context.

## Architecture

**Passage memories.** A shared 64-dimensional word table encodes weighted bags of words. Each passage owns a residual neural network with one tanh unit and two learned peer gates. The unit projects the input onto a learned direction, then returns a 64-dimensional correction. Each network evaluates its two neighbors on the same input, weights their corrections and adds its own. Neighbors come from adjacent windows in the same collection and edition, with a self connection at a boundary. The loss on one experience sends gradients through the local unit and both peers. The graph is fixed for this corpus. Connections learn their strength. New topics and relationships do not appear autonomously.

**Training.** Eight passes optimize symmetric in-batch contrastive prediction between the two 32-word halves of each window, with an auxiliary shared-encoder objective. During training each input token is independently masked with probability 0.12. The vocabulary has 40,960 entries including padding. A separate evaluation fit excludes every fifth row. All 186,958 rows enter the final fit. A second stage freezes the text table and runs six passes over the local networks. It bounds the length of each residual before normalization to less than 0.22. The target is a unit vector formed from the local encoding plus 0.18 times each of the two available neighboring encodings, using self at missing edges. Gradients flow through the local and peer networks. This stage was added after the first retrieval test. See [refine.py](refine.py) and the second split in [replicate.py](replicate.py). Normalized vectors for full windows are precomputed and quantized for the browser. It embeds new prompts and ranks candidates live. It does not retrain on private prompts.

**Multimodal alignment.** Each of 32 topics starts from its learned word vector and the centroid of matching passage vectors. Two MLPs map 16 by 64 grayscale crops and 32 by 32 time-normalized log spectra into the same 64-dimensional space. Training updates both networks and the text anchors with image, speech, fused classification, mutual cosine and anchor retention losses. The main passage model stays fixed at this stage. All images were rendered locally with typefaces. Speech was synthesized with eSpeak NG. These are word-level pairings. The original texts do not supply photographs, human narrations or recitations.

**Prompt ranking.** Offline ranking requires at least one exact term and combines normalized weighted term overlap with 0.85 times learned similarity. Named work filters, stop words, reference lookup and the ambiguity note are explicit software logic. Desktop mode also runs MiniLM on a shortlist before presenting it. For comparisons and topic questions, the browser identifies contiguous spans of 7 to 24 words covering all resolved terms. Word boundaries, repeated words, and simple English clause cues affect the selection. The server reconstructs each candidate from its original token offsets and uses MiniLM for a second ranking pass. Every requested work must contribute. The short comparison sentence is constructed from wording cues in the chosen excerpts. The optional desktop check asks frozen FLAN-T5-small for candidates and adds a small bonus for agreement with BERT on the same passage. The low-rank quotation adapter from 16.1 is unchanged. Audio and images are decoded in the browser. The desktop service receives the prompt, topic terms including recognized words, source IDs, token offsets and passage IDs or an extract cue. It does not send them to a hosted inference service.

**Reader.** We initialized a new two-logit span head on [Google BERT Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) and updated the complete model on SQuAD 2.0. The reader predicts start and end positions. For questions without an answer it learns to select the classification token. The first SQuAD epoch provides a shared checkpoint. The general reader continues on SQuAD for one more epoch. The book specialist branches at the first checkpoint and trains for two epochs on a mixture of 15,330 generated questions and 5,500 SQuAD training examples. The generated questions include sentence fragments. A missing literal answer in a shuffled context is a noisy negative label. They are not human annotations.

The browser recreates the two transformer layers, attention, layer normalization and span search in JavaScript. It reads row-wise int8 weights, rebuilding floating-point weights for computation. The specialist tended to emit larger raw scores on the development prompts. We divide its margin by three before combining the general and specialist margins over the null answer with weights 0.65 and 0.35. Disagreement incurs a penalty. The two checkpoints are correlated. Their agreement cannot verify the source claim. It accepts a span only if the combined score is positive and text checks pass. It checks for a topic nearby, word boundaries, answer length and repetition for “who” questions. Location and duration prompts have extra wording checks. Paired time expressions can be extended to keep both units together. These heuristics can reject good answers and admit bad ones. The reader has no free-form dialogue or theological reasoning objective.

## Data and provenance

The first 72,296 windows come from [SenseLab Readings](../../readings/README.md). The extension contains 114,662 windows. It includes historical commentaries, translations, philosophical texts and retellings. It is neither comprehensive nor balanced. The Mahabharata and Summa Theologica account for 37,804 and 33,665 windows respectively. The names in the selector refer to works and compilations. Do not treat them as representative samples of religions.

Each manifest entry specifies the edition, URL, SHA-256 of the downloaded file and an inclusive one-based line range. The preprocessing script selects the body, omits some boilerplate, strips punctuation, keeps apostrophes inside words, splits into consecutive 64-word windows and discards partial tails. It removes exact normalized matches after stripping non-ASCII letters and marks. Four candidate windows were skipped. Notes, front matter and near-duplicates may remain. Source lines can change in later editions. Check the original before quoting.

The reader uses [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang, building on Rajpurkar, Zhang, Lopyrev and Liang. See [CC BY-SA 4.0](SQUAD-LICENSE.txt). The downloaded JSON stays in the local work directory. The Google checkpoint and vocabulary are distributed under [Apache 2.0](QA-LICENSE.txt). The model is modified by fine-tuning, replacement of the pretraining head and quantization. See [fetch_qa.py](fetch_qa.py) for the pinned training inputs. The optional language models are fetched separately using the existing [model manifest](../v13/models.sha256).

## Reproduce training

Use Linux with the DejaVu and Liberation TTF families. See [fonts.json](fonts.json) for the specific training and held-out fonts. The original test also used Lato and Merriweather. Recreating the exact font-dependent results requires those files in the recorded locations. Python 3.12 and CPU PyTorch 2.6.0 were used. From the repository root, run the following inside a separate Python environment.

```sh
python -m pip install -r discovery/v13/requirements.txt
python -m pip install scikit-learn==1.8.0 Pillow==13.0.0 espeakng-loader==0.2.4
# The release already contains the processed text. To rebuild the extension
# from the network, run python discovery/v17/corpus.py first.
python discovery/v17/text.py
python discovery/v17/text.py --control
python discovery/v17/peers.py
python discovery/v17/refine.py
python discovery/v17/replicate.py
python discovery/v17/refine.py --deploy
python discovery/v17/sensors.py
python discovery/v17/joint.py
python discovery/v17/export.py
python discovery/v17/check.py
python discovery/v17/checkpoint.py
python discovery/v17/portable_eval.py
python discovery/v17/fetch_qa.py
python discovery/v17/train_reader.py
python discovery/v17/portable_qa.py
python discovery/v17/domain.py
python discovery/v17/probes.py discovery/v17/domain.gz discovery/v17/domain_probes.json
python discovery/v17/qa_parity.py discovery/v17/domain.gz
python discovery/v17/evaluate_qa.py
python discovery/v17/probes.py
python discovery/v17/qa_parity.py
python discovery/v17/test_answers.py
python discovery/v17/build.py SenseLab17.html SenseLab17.zip
```

Intermediate files go into discovery/work. The training commands replace local checkpoints. The full ZIP adds full17.safetensors with unquantized text, peer and sensor parameters plus qa-1.safetensors, qa-2.safetensors and domain.safetensors with the reader parameters. The small frozen quotation adapter is already provided. A complete training run requires CPU time, several GB of RAM and internet access for the base model and question data. The standalone build uses the repository weights and requires no downloads.

To recreate the comparisons, copy discovery/work/v17final/control.json and discovery/work/v17/qa.json to the version folder after training. The parity test requires Node.js. For the browser tests install Playwright and Chromium, then run the following commands from the repository root.

```sh
python discovery/v17/regression.py SenseLab17.html
python discovery/v17/browser_test.py
python discovery/v17/browser_probes.py SenseLab17.html
python discovery/v17/browser_probes.py SenseLab17.html --cases discovery/v17/holdout.json --out discovery/v17/holdout_results.json
```

For regression.py and browser_test.py, supply http://127.0.0.1:8160/ as the only argument to exercise a running desktop server. Set CHROMIUM to a local executable to use a specific browser build. A mobile viewport in Chromium does not test an iPhone or Android device.
