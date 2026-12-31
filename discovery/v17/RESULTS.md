# SenseLab 17 | Training results

**Jijo John** · [Run and reproduce](README.md)

## What changed

| Training input | 16.1 | 17 |
|---|---:|---:|
| English work groups | 22 | 66 |
| Passage networks | 72,296 | 186,958 |
| Normalized words | 4,626,944 | 11,965,312 |
| Vocabulary slots | 24,576 | 40,960 |
| Contrastive epochs | 5 | 8 |
| Local refinement epochs | 0 | 6 |
| Synthetic training pairs | 3,200 | 9,600 |
| English image and speech classes | 32 | 32 |
| SQuAD 2.0 training questions | 0 | 130,319 |

The full passage model has 24,304,540 local parameters, 2,621,440 embedding entries and 64 dimensions per passage. Two span readers share a training history and each contain 4,369,666 parameters. The passage networks, sensory encoders and reader train in separate stages. SQuAD questions do not become religious passages. The optional FLAN quotation adapter is unchanged.

## Does expanding the collection help?

Each test asks which of 16 endings follows a held-out first half. Decoys come from the same work group. Random selection averages 6.25%. The split withholds indices equal to 1 modulo 5. Training sees 149,566 of the 186,958 windows. Evaluation excludes groups with fewer than 16 candidates. No held-out passage adapter, vocabulary count or neighbor participates in fitting this model. The final search index uses a separate full-data fit.

| Fit and evaluation | Questions | Term overlap | Shared encoder | Combined |
|---|---:|---:|---:|---:|
| 16.1, original set | 14,445 | 43.23% | 40.84% | 47.44% |
| 17 settings, original data only | 14,445 | 43.27% | 41.95% | 48.02% |
| 17 expanded fit, original test | 14,445 | 43.21% | 44.96% | 48.61% |
| 17 expanded fit, new groups | 22,933 | 47.98% | 47.02% | 52.59% |

The first three rows have the same test indices and candidate generation. The last two use one expanded model. With the 17 settings, adding the books raised the shared score by 3.02 percentage points and the combined score by 0.59 points. The size control uses 57,837 windows and the same epoch count, so the larger fit also takes more optimization steps. Vocabulary and term weights are recomputed from each training split. These are single-seed comparisons, with uniform credit for ties. Similar passages, adjacent material and other translations may overlap across splits. The task tests continuity within familiar works.

[16.1 report](../v16/continuation.json) · [Matched control](control.json) · [Expanded fit](continuation.json)

## Do the links help?

We separately asked a held-out 64-word query to retrieve its immediately preceding window from 16 training windows in the same edition and group. All candidates precede some held-out query, so an absent right-hand neighbor cannot reveal the answer. The query uses only the shared encoder. The index contains candidate vectors from trained memories. There are 37,365 queries, with smaller groups omitted. The same 15 nonzero cyclic offsets in a random ordering are used within a group. Credits for ties are fractional.

| Training graph | Shared score | Memory score |
|---|---:|---:|
| Two shuffled peer links per node, preserving graph structure within each edition | 52.92% | 33.36% |
| Self links only | 53.14% | 37.27% |
| Adjacent passages | 52.97% | 39.35% |
| Adjacent with bounded correction | 52.97% | 53.64% |
| Adjacent with bounded correction and six refinement passes | 52.97% | 55.31% |

The original adapters hurt retrieval despite their training loss falling. We introduced the last two rows after observing that failure. The cap alone accounts for much of the recovery. Refinement optimizes agreement with a fixed local context target. The task itself rewards proximity, so a direct average is an important control. The test does not isolate cross-network gradients from the choice of neighbors.

[Graph controls](peers.json) · [Post hoc refinement](refine.json)

### Second split and a simple baseline

We moved the excluded windows to indices equal to 3 modulo 5, changed the model and candidate seeds, and repeated the fit. All 37,363 queries were excluded from this new fit. These windows appeared in earlier training runs, so this is a sensitivity check within the same collection.

| Candidate representation | Top one |
|---|---:|
| Shared encoding | 53.27% |
| Learned, bounded and refined network | 55.41% |
| Direct refinement target, weights 1, 0.18 and 0.18 | 55.68% |
| Equal-weight sum of the local and two neighbor vectors | 57.73% |

All vectors are normalized after combining them. An unavailable neighbor points to the local window. In this task each candidate has an excluded right neighbor. The equal-weight method generally adds one preceding vector to two copies of the local one. It wins here. This comparison provides no evidence for an advantage of learned passage corrections over simple context averaging. The browser retains the refined network for studying the proposed mechanism. Search combines quantized vectors with lexical overlap and the table evaluates floating-point vectors alone.

[Second-split results](replicate.json)

## Printed and spoken topics

Both portable checkpoints were evaluated on the same 768 examples per modality, with held-out fonts and synthetic voice variants. The original 16.1 voice renderings differed slightly on regeneration. We compared both checkpoints on the new arrays. The first 3,200 examples were regenerated and a further 6,400 pairs were added. The final encoders trained for 32 epochs with the refined passage centroids.

| Correct out of 768 | 16.1 | 17 |
|---|---:|---:|
| Printed word | 763 | 766 |
| Synthetic speech | 768 | 765 |
| Matching pair | 768 | 768 |

The larger run traded three audio successes for three additional image successes. It left matching-pair accuracy unchanged. Before retraining against the revised passage centroids, the first 17 run scored 765, 768 and 768 respectively. A shifted audio label makes a conflicting pair. Raw fusion alone still assigned a score of at least 0.60 to 412 of 768 such pairs. The interface separately checks for conflicting recognized topics. These tests do not measure human speech, unconstrained images or unfamiliar words.

[Same-input comparison](portable_eval.json) · [Sensor diagnostics](sensors.json) · [Fonts and voices](fonts.json)

## General reader

We trained every parameter of BERT Tiny for two epochs, [4,074 optimizer updates](training.json) with batches of up to 64, using all 130,319 SQuAD 2.0 training questions. The training script takes one crop per example, keeping the first gold span for positive examples. Training uses at most 192 tokens, with up to 46 question pieces. The classification token represents no answer. The loss averages the start and end cross-entropies. The initial checkpoint had a randomly initialized answer head.

This local development evaluation uses all 11,873 questions, including 5,928 answerable ones. It considers only the first 384 tokens, up to 12 candidates per endpoint and at most 30 tokens per span. A nonempty prediction must beat the null score. The script uses case, punctuation, English article and whitespace normalization. These are local measurements with a shortened context, unsuitable for ranking against official submissions.

| Full-precision checkpoint | Training loss | Overall exact match | Overall token F1 | Exact on answerable | Correct abstention |
|---|---:|---:|---:|---:|---:|
| First epoch | 2.7252 | 48.88% | 50.43% | 16.09% | 81.56% |
| Second epoch | 2.1808 | 46.35% | 49.17% | 24.06% | 68.58% |

An always-empty prediction would get about 50.07% overall exact match. Both checkpoints fall below that baseline. The second epoch improves exact match for answerable questions by 7.97 percentage points while losing 12.99 points of correct abstention. The general reader uses epoch two in the app. It attempts more answers. If forced to give an answer on all answerable questions, epoch two reaches 35.66% exact match and 48.31% token F1.

The general reader shipped in the file has int8 weights and a 192-token budget. On the same development questions with a search over every valid span of up to 30 tokens, this single reader achieved 46.29% overall exact match, 49.03% token F1 and 22.72% exact match on answerable items. The changed context length and span search prevent attributing the difference to quantization alone. This score excludes collection retrieval, the book specialist and interface safeguards.

[Training and development scores](qa.json) · [Exported general reader](quantized_qa.json)

## Book specialist

The specialist branches from epoch one. We used five types of automatic English prompts based on names, relationships, roles, durations and surrounding words. We generated 11,500 span labels and 3,830 examples paired with a different window in the same group that lacks the original answer string. Some of these questions are fragments or have an alternative answer. The two additional epochs each include 5,500 reused SQuAD training examples. Mean losses were 1.2574 and 1.0048.

With the reference passage supplied, the original 15 factual prompts and 14 deliberately unsupported prompts gave these results. These development examples motivated the specialist and the browser checks.

| Exported checkpoint | Answered out of 15 | Exact out of 15 | Correct refusals out of 14 |
|---|---:|---:|---:|
| General, first epoch | 6 | 1 | 13 |
| General, second epoch | 8 | 3 | 12 |
| Specialist | 15 | 6 | 6 |

The specialist extracts more correct answers but also guesses on eight unsupported questions. This motivated combining it with the general reader. Both share the first epoch. Agreement is weak evidence because they can share errors.

[Specialist training](domain.json) · [First epoch](probes_first.json) · [Second epoch](probes_results.json) · [Specialist responses](domain_probes.json)

## Browser questions, including retrieval

Each prompt specifies the work through the collection selector. The browser searches all its passages. It only receives the question and selector. The tests check that a returned answer is a substring of its cited window. We checked that the specialist's generated training data included none of the exact prompt strings or reference windows in these two sets. The full passage index does include the source material. The test measures finding and reading known text. It does not test knowledge of unseen books.

| Set | Prompts | Gold string retrieved | Exact answers | Other returned strings | No short answer |
|---|---:|---:|---:|---:|---:|
| First checkpoint and initial interface, development | 15 | 13 | 2 | 3 | 10 |
| Final two-reader interface, development | 15 | 13 | 5 | 3 | 7 |
| Final interface, fresh questions | 15 | 14 | 10 | 3 | 2 |

“Gold string retrieved” requires the expected normalized text in one of the displayed windows, even if it appears there in a different role. On the development prompts the first result informed later changes to both training and software. We selected the fresh questions by hand from passages with explicit names and checked them after the final reader rules were fixed. The two sets have different difficulty. The fresh questions are a small diagnostic, not a population accuracy estimate. The app also routes some non-factual questions to topical evidence with no short answer.

On the fresh prompts, the reader correctly returned Elijah for the whirlwind, Daniel for the lions' den and Arjuna for the question about kneeling. It returned “Bethlehem of Judea” for the target “Bethlehem”, which fails strict matching despite containing the location. It also returned Krishna where the requested father was Pandu and Jacob for the target Nephi. On the development prompts it incorrectly chose Christ as a location. A citation proves the selected words occur, not that the relationship is right.

[Initial prompts and responses](browser_first.json) · [Final development responses](browser_probes.json) · [Fresh questions and responses](holdout_results.json)

## Comparison and implementation checks

The comparison path remains separate from short factual extraction. It requires a topic-bearing span in each requested source. A rule-based summary can describe wording cues. It should not be used to characterize a religion. In the offline peace comparison, the selections included Psalm 122 and the Quran edition 2800 lines 25097 to 25103. No short factual answer was substituted for the comparison.

JavaScript and Python reproduced the same nine best spans per checkpoint on a small runtime check. The largest absolute margin difference was below 0.00002. Seven unit tests cover the evidence rules. The gradient test checks ordinary and bounded passage corrections and verifies that detaching peer updates blocks peer gradients. Browser tests exercise a 390-pixel viewport, 12 topic or comparison cases, missing evidence, a nonexistent term, and conflicting audio and image labels. These are software checks. They do not establish real-world multilingual or multimodal accuracy.
