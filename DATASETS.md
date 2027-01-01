# Data sources and distribution

The repository includes the data needed for the browser demonstrations, the synthetic observations and results, major benchmark archives and trained checkpoints. Raw downloads and external model files are kept separate when large or when redistribution terms need review. Keep upstream notices with their respective files.

| Dataset or program | Contents and source |
|---|---|
| SenseLab 30 recurrent translator | The [seeded training grammar](discovery/v30/program_data.py) generates prompts and Python references. The [checks](discovery/v30/program_checks.py) include separate hand-written probes. No pretrained model or external solution corpus is used for this component. |
| SQuAD 2.0 | Rajpurkar, Jia and Liang, [Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/), including Wikipedia passages, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [input adapter](discovery/v30/passage_data.py) verifies downloads and derives sentence labels and numerical features. The repository includes the resulting [quantized reader and vocabulary](discovery/v30/passage.json) under the same terms and [aggregate metrics](discovery/v30/passage_results.json). The original question and passage files are downloaded only for optional training and evaluation. |
| Synthetic transformations | [Recorded outcomes](replication/results/) and seeded generators in replication. No external data. |
| MNIST | Y. LeCun, C. Cortes and C. J. C. Burges. [Keras split](https://keras.io/api/datasets/mnist/). Example images, fitted features, checkpoints and outcomes are included. Fetch the original image arrays with the command below. |
| Fashion-MNIST | H. Xiao, K. Rasul and R. Vollgraf. [Original project](https://github.com/zalandoresearch/fashion-mnist). Four compressed IDX files are in image_experiments/data. [MIT notice](image_experiments/Fashion-MNIST-LICENSE.txt). |
| Free Spoken Digit Dataset | Z. Jackson and contributors, [v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original archive in image_experiments/data/digits.zip. The clips and derived acoustic features retain CC BY-SA 4.0. Some copies are padded, resampled or transcoded. |
| Speech Commands | Pete Warden, [v0.02](https://arxiv.org/abs/1804.03209), [CC BY 4.0](speech/Speech-Commands-LICENSE.txt). Includes named samples, model parameters, features, file manifests and official split assignments for the studied subset. Fetch the 2.43 GB source archive separately. |
| LoCoMo | Maharana et al., [LoCoMo](https://github.com/snap-research/locomo). The project includes ranked indices and evaluation results. Fetch the original dialogues separately. The optional [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) reader is downloaded separately under its upstream terms. |
| ARC-AGI and ARC-AGI-2 | François Chollet and ARC Prize. [ARC-AGI](https://github.com/fchollet/ARC-AGI) and [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) archives in memory/original/data, with [Apache 2.0](memory/original/app/LICENSE.txt). Derived challenge, key and result JSON files separate inference from scoring. |
| RE-ARC | Michael Hodel, [RE-ARC](https://github.com/michaelhodel/re-arc). Generated pairs, DSL and verifiers in memory/ref, [MIT notice](memory/ref/LICENSE). The split manifest and browser extracts are derived from that archive. |
| World English Bible | [eBible.org](https://ebible.org/engwebp/), 66-book edition in bible/bible.zip. Public-domain text. Attribution and trademark information are in the original archive. Empty verse entries were skipped. |
| Cross-references | [OpenBible.info](https://www.openbible.info/labs/cross-references/), [source archive](bible/links.zip) dated December 28, 2026 and marked CC BY. We filtered, expanded ranges, deduplicated and evaluated the resulting links. |

## Fetch omitted sources

Run these in the root. The script checks the original SHA-256 digests and stops if an upstream file has changed. The commands require Python 3.12 and curl.

~~~sh
python scripts/datasets.py mnist
python scripts/datasets.py speech
python scripts/datasets.py dialogue
python scripts/datasets.py reader
~~~

The first three commands can also be run with `python scripts/datasets.py all`. The reader separately adds about 1 GB. For the five-word experiment, reuse speech/data/speech.tgz as concepts/data/speech.tgz or let its own script fetch another copy. The numbered files in weights are pieces of trained arrays and the RE-ARC archive. Use `python scripts/restore.py` before Python inference. Personal notebooks, credentials, temporary training directories and generated caches are excluded from the repository.


## Passage continuation

[Study and source credits](readings/README.md) · [Edition URLs, raw SHA-256 hashes and line ranges](readings/sources.json). The 22 groups include scriptures, selected translations, poetry, adaptations and commentary. The included corpus is a derived research dataset of normalized word windows. In readings, run `python restore.py` to restore it and the trained refit.

## Text generation

[Word by word](generate/) reuses the 22-work passage dataset and the original held-out split. Only the 57,816 training passages supply vocabulary counts, language model updates, memory parameters and retrieval index entries. The browser model bundles integer-encoded training passages. The same edition credits and source terms apply.

## Story writer

[Prepare the data](story/prepare.py) downloads and verifies the inputs for [this separate experiment](story/README.md). The first 160,000,000 bytes of the [TinyStories V2 GPT4 training file](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) yield 100,000 selected stories. The validation file supplies 256 development and 1,744 evaluation stories. The dataset by Ronen Eldan and Yuanzhi Li is synthetic and listed under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). The raw text stays outside Git. The browser file includes derived topic IDs, learned weights and a reduced vocabulary. See [TinyStories](https://arxiv.org/abs/2305.07759) and [tinyllamas](https://huggingface.co/karpathy/tinyllamas) for the original work and initialization.

## Story memory

[Story memory](story/next/) reuses the above story split for the revised decoder. The separate ownership experiment uses 60,000 simulated sequences, each with eight labeled steps. Recreate them from [the generator](story/next/data.cjs). Raw arrays stay under story/next/work/. [Results and limitations](story/next/RESULTS.md)

## Relation discovery

The [relation explorer](discovery/) uses 44,800 training and 11,200 validation sentences from [FewRel](https://github.com/thunlp/FewRel). [Data preparation](discovery/prepare.py) downloads both Wikipedia splits, checks their digests and separates the scoring labels. The encoder uses masked entity spans and shared target IDs. A separate endpoint finder trains on span annotations. The experiment uses no relation labels to train either model. [Results and limitations](discovery/RESULTS.md) include a separate invented-word diagnostic.
