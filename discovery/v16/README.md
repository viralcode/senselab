# SenseLab 16.1 | Reading room

**Jijo John** · [jijojohn.me](https://jijojohn.me) · [Measured results](RESULTS.md) · [Edition manifest](../../readings/sources.json)

Search 72,296 normalized English passages from [22 works and collections](../../readings/README.md) by typed prompt, printed word, synthesized speech or combined inputs. This is a reading experiment alongside [SenseLab 15](../v15/README.md). It uses a new passage graph. The seven-world simulator is unchanged.

## Run locally

From the repository root with Python 3.12, build the standalone HTML using just the standard library.

```sh
python3.12 discovery/v16/build.py SenseLab16.1.html
```

Open SenseLab16.1.html in a modern browser. The index.html file is a template. The HTML includes the passage index, weights and example inputs. No server is needed. It uses DecompressionStream and runs locally. Opening an edition link visits its external source.

For an optional local reader, run the following command instead.

```sh
python3.12 discovery/v16/start.py
```

The desktop launcher installs dependencies in an isolated environment, downloads approximately 385 MiB of verified model assets and opens a loopback service on port 8160. See [START.txt](START.txt). Linux with Python 3.12 was used for testing. The package supports Python 3.11 and 3.12. A fresh installation on Windows or macOS was not tested.

## Prompts and inputs

- Ask “What does the Bhagavad Gita say about duty?” or “Compare mercy in the Bible and the Quran”. Comparisons show the source of each excerpt and describe wording cues when available. The reader withholds a comparison if a requested work lacks a short excerpt covering the topic. A follow-up about “both religions” reuses the works from the previous search when available. Follow up with “What about the Dhammapada?” to reuse the last topic in this tab.
- Enter a Bible reference such as “John 3:16”. This deterministic lookup returns the surrounding windows. It bypasses neural scoring. The ambiguous term “ark” has an explicit vocabulary clarification because the World English Bible calls the flood vessel a ship.
- Expand the example panel. Play a sound or inspect a printed word. Select **Use audio** or **Use image**, then search. Attachments contribute a learned vector and a recognized word. Their file names are ignored. Each input under 5 MB can contain one of 32 English words. Use a short clip under six seconds or a high-contrast print crop. Wrong or out-of-set inputs can receive high scores. The browser blocks low scores and disagreements between recognized image and speech labels.
- Desktop mode also offers **Ask the local reader**. For comparisons it ranks short, topic-bearing spans by source. For factual prompts it checks generated candidates against a displayed passage and ranks their surrounding context. A second occurrence is required for questions starting with “who”. **Generate short extract** uses a separate trained adapter and checks its output against the selected window. These checks establish textual occurrence only. Always check meaning, translation and context.

## Architecture

**Passage memories.** A shared 64-dimensional word table encodes weighted bags of words. Each passage owns a residual neural network with one tanh unit and two learned peer gates. The unit projects the input onto a learned direction, then returns a 64-dimensional correction. Each network evaluates its two neighbors on the same input, weights their corrections and adds its own. Neighbors come from adjacent windows in the same collection and edition, with a self connection at a boundary. The loss on one experience sends gradients through the local unit and both peers. The graph is fixed for this corpus. Connections learn their strength. New topics and relationships do not appear autonomously.

**Training.** Five passes optimize symmetric in-batch contrastive prediction between the two 32-word halves of each window, with an auxiliary shared-encoder objective. A separate evaluation fit excludes every fifth row. All 72,296 rows enter the final fit. Normalized vectors for full windows are precomputed and quantized for the browser. It embeds new prompts and ranks candidates live. It does not retrain on private prompts.

**Multimodal alignment.** Each of 32 topics starts from its learned word vector and the centroid of matching passage vectors. Two MLPs map 16 by 64 grayscale crops and 32 by 32 time-normalized log spectra into the same 64-dimensional space. Training updates both networks and the text anchors with image, speech, fused classification, mutual cosine and anchor retention losses. The main passage model stays fixed at this stage. All images were rendered locally with typefaces. Speech was synthesized with eSpeak NG. These are word-level pairings. The original texts do not supply photographs, human narrations or recitations.

**Prompt ranking.** Offline ranking requires at least one exact term and combines normalized weighted term overlap with 0.85 times learned similarity. Named work filters, stop words, reference lookup and the ambiguity note are explicit software logic. Desktop mode also runs MiniLM on a shortlist before presenting it. For comparisons and topic questions, the browser identifies contiguous spans of 7 to 24 words covering all resolved terms. Word boundaries, repeated words, and simple English clause cues affect the selection. The server reconstructs each candidate from its original token offsets and uses MiniLM for a second ranking pass. Every requested work must contribute. The short comparison sentence is constructed from wording cues in the chosen excerpts. The frozen FLAN-T5-small model handles factual questions on up to six excerpts. A separate low-rank update to decoder cross-attention is trained for copying short extracts. Audio and images are decoded in the browser. The desktop service receives the prompt, topic terms including recognized words, source IDs, token offsets and passage IDs or an extract cue. It does not send them to a hosted inference service.

## Reproduce training

Use Linux with the DejaVu and Liberation TTF families. See [fonts.json](fonts.json) for the specific training and held-out fonts. The original test also used Lato and Merriweather. Recreating the exact font-dependent results requires those files in the recorded locations. Python 3.12 and CPU PyTorch 2.6.0 were used. From the repository root, run the following inside a separate Python environment.

```sh
python -m pip install -r discovery/v13/requirements.txt
python -m pip install scikit-learn==1.8.0 Pillow==13.0.0 espeakng-loader==0.2.4
python discovery/v13/fetch.py
python discovery/v16/text.py
python discovery/v16/sensors.py
python discovery/v16/joint.py
python discovery/v16/export.py
python discovery/v16/reader.py
python discovery/v16/check.py
python discovery/v16/checkpoint.py
python discovery/v16/build.py SenseLab16.1.html SenseLab16.1.zip
```

Generated training intermediates live in discovery/work. The public runtime files are weights.gz and reader.safetensors. The full training bundle also includes discovery/work/full16.safetensors with the full-precision embeddings, per-passage networks, input encoders and vocabulary metadata. Pretrained base models are downloaded separately. Training regenerates the reports and overwrites checkpoints. For an optional browser test, install Playwright and Chromium, then run `python discovery/v16/browser_test.py` beside the generated HTML at repository root. Add `http://127.0.0.1:8160/` as the final argument to test an already running desktop server.

Historical translations, selections, notes and adaptations vary in scope. The Mahabharata accounts for 37,804 windows, over half of the collection. These rankings do not measure the importance of an idea within a tradition. Consult the edition manifest for provenance and source conditions.
