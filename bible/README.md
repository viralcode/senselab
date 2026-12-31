# Between the verses

A Sense Lab experiment for Jijo John · [jijojohn.me](https://jijojohn.me)


## The robe and the ring

In Luke 15:22, the father welcomes his returning son with a robe and a ring. The highest ranked passage was Genesis 41:42. There, Pharaoh clothes Joseph in fine linen and gives him his signet ring. A reader might see two public gestures of honor, one marking restoration to a family and the other an appointment to authority. That comparison is a human interpretation. The model retrieved the passage. It did not infer the author's intent. The BM25 comparison did not include it in the first ten. The isolated verse networks also put it first.

In Luke 22:33, Peter promises to go to prison and even die with Jesus. The linked network found John 13:37 first. Reading one verse further in each book shows that both accounts move directly to Jesus predicting Peter's three denials. The context-only comparison also put John 13:37 first. BM25 instead selected Psalm 7:13.

A failure is worth trying too. For Luke 23:43 the linked model ranked Matthew 18:19 first. None of the top five were listed in the evaluation key. These examples were selected for illustration after testing.

## What was trained

This is a text adaptation of the earlier Sense Lab memory architecture. The functions for propagating gradients between memories and through the hidden units are copied from the earlier graph.py into sense_grad.py. We trained new weights. No grid checkpoint, language model, external API or pretrained Bible embeddings were used.

We used the 66-book World English Bible download, with five empty verse slots skipped. All 1,150 nonempty verses of Luke were held out. We fitted text features on 29,948 verses in the other 65 books. No training links used Luke as either source or destination. The accounts in other Gospels can still overlap in wording or events. The task deliberately measures retrieval of such overlap.

OpenBible.info provides positive examples of links, not exhaustive labels. We retained directed links to other books with positive vote counts and spans of 1 to 30 verses. We expanded ranges and removed duplicate pairs. There were 241,002 eligible source records outside Luke, yielding 417,421 distinct verse pairs. Cross-references were used as supervision, never as inference features. For each query we retrieved 64 candidates using word and bigram TF-IDF scores for the verse and up to two neighbors on each side in the same chapter. We kept the best 16 verse matches, then filled remaining places using the larger of verse and context similarities. No known answers were inserted. In the final training shortlist there were 58,268 labeled positives across 18,220 queries, or 1,166,080 candidate comparisons per epoch. Queries without listed matches in the shortlist did not enter the supervised loss.

A shared 13-input neural network with 24 ReLU units scores each pair. A second layer of memory comprises 29,948 small verse networks. Each has its own weights, a fixed random projection of its verse text and a bias input. Two tanh units are active at first, then four from the second pass. Each network produces a learned scalar adjustment. For a candidate, 55% of its memory score comes from itself and 9% from each of its five text neighbors. This score is a query-independent preference for a candidate, while the shared scorer handles query-dependent matching. A softmax across candidates targets uniform probability on the listed matches. The loss sends gradients through the group to each local network. Neighbor selection and link weights are fixed. Training ran for 14 epochs with seed 608. The shared comparison disables memory, and the isolated comparison trains each candidate without peer links.

## Evaluation

Of the 1,150 nonempty Luke verses, 1,091 had qualifying outbound links. A hit means at least one returned verse appears in the filtered reference list. This does not measure whether every retrieved result was relevant or the answer was theologically correct. Of those 1,091 queries, 851 had any listed match in the shortlist. Candidate selection thus limits this architecture even with ideal ranking.

| Ranker | First result | Top five | Top five rate |
|---|---:|---:|---:|
| Verse TF-IDF | 330 | 543 | 49.8% |
| Context TF-IDF on shortlist | 321 | 518 | 47.5% |
| BM25 over all destination verses | 410 | 590 | 54.1% |
| Shared neural scorer | 423 | 599 | 54.9% |
| Isolated verse networks | 395 | 610 | 55.9% |
| Linked verse networks | 414 | 617 | 56.6% |

The linked version gained 34 top-five hits over isolated networks but lost 27. Resampling 24 Luke chapters in 10,000 paired draws gave an approximate 95% interval of −0.39 to +1.75 percentage points for the net difference. The seven extra hits are inconclusive evidence for peer learning. The shared scorer led on first-result accuracy. The stronger whole-index BM25 comparison was added after inspecting the initial run. Its scoring uses unigram term counts, k1 of 1.2 and b of 0.75.

After the main run we repeated the neural training with four additional seeds and the same data, features and fixed projection. We kept the original model deployed. This checks initialization and training-order sensitivity, not generalization to other books or translations.

| Seed | Shared top five | Isolated top five | Linked top five |
|---|---:|---:|---:|
| 608 | 599 | 610 | 617 |
| 609 | 608 | 619 | 619 |
| 610 | 602 | 603 | 612 |
| 611 | 601 | 607 | 613 |
| 612 | 603 | 621 | 617 |

## Run locally

Use Python 3.12, NumPy, SciPy and scikit-learn. Node 24 is used for the browser inference check. Run commands in the extracted folder.

    python -m pip install -r requirements.txt
    python search.py Luke.15.22
    python search.py Luke.22.33
    python search.py "defend the widow and seek justice"
    bash reproduce.sh

The CLI accepts verse identifiers in the notation shown in predictions.json and free text. For raw phrases it uses the query as its own context. Free text has not been benchmarked. The search universe excludes Luke. To rerun the complete experiment use a fresh extraction on Linux. The reproduction script overwrites weights and logs, rebuilds the web model inputs and checks the JavaScript ranking. The public inputs and checkpoints are included. The full user interface is hosted separately. In the live exercise the neural ranking uses browser computation on precalculated text features, while BM25 uses saved search results. The original JavaScript check reproduced all 1,150 ordered top-ten lists from Python.

## Files and attribution

- bible.zip contains the [World English Bible, 66-book edition](https://ebible.org/Scriptures/engwebp_vpl.zip), public domain. Original archive and copyright information retained. World English Bible is a trademark of eBible.org.
- links.zip contains [OpenBible.info cross-references](https://www.openbible.info/labs/cross-references/) dated December 28, 2026. [Original download](https://a.openbible.info/data/cross-references.zip). Data marked CC BY in the source, attribution to OpenBible.info. Filtering, range expansion, scoring and evaluation are our adaptations.
- linked.npz, local.npz and shared.npz store the model parameters. predictions.json, metrics.json, bm25.json and the logs document the evaluation. corpus.py, learn.py, sense_grad.py and test.py implement the experiment.
