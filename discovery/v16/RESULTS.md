# SenseLab 16.1 | Evaluation

## Answer selection in 16.1

The original desktop reader returned “a trumpet” for a comparison of peace because that phrase occurred at the end of a relevant passage. A successful substring check said nothing about relevance or coverage of the other source. In addition, a nonempty typed prompt could drop the topic recognized from media at answer time.

The update changes selection and rendering with the existing checkpoints. The browser uses topic-aware context spans, separately attributed for each requested collection. The desktop service verifies span offsets and ranks relevant alternatives per source. A rule-based summary describes surface language such as instructions or blessings. The local reader still uses FLAN-T5 for factual questions. Broad interpretations, implicit relations and paraphrases without direct word matches remain difficult. The browser and desktop can choose different passages because the desktop also uses MiniLM.

The [browser regression suite](regression.py) exercises 12 answer cases with 3 additional checks for absent coverage, unknown terms and contradictory media. It checks that returned spans contain the topic, occur verbatim in the corresponding displayed window, and cover distinct works. Three cases use a printed word, a spoken word and both together with a prompt naming the works. The [unit tests](test_answers.py) cover unrelated text, two passages from the same work, missing sources, truncated negation and invalid offsets. These are development regressions. They do not measure general reasoning accuracy or prove that every excerpt preserves the sense of the original.

Run from the repository root with NumPy, Playwright and Chromium installed. The final command assumes the desktop server is running.

```sh
python discovery/v16/test_answers.py
python discovery/v16/build.py SenseLab16.1.html
python discovery/v16/regression.py SenseLab16.1.html
python discovery/v16/regression.py http://127.0.0.1:8160/
```

## Training results carried over from 16.0

The most useful text result is that word overlap and neural scoring worked better together on a limited continuation task. The visual and audio results concern recognition of synthetic one-word inputs. None of these percentages measures theological accuracy or broad question answering.

## Text continuation

A separate fit used 57,837 windows. Every fifth window, starting at index one, was withheld. The model received a 32-word prefix and 16 potential endings sampled from the same collection, one correct. Of 14,459 held-out windows, 14,445 qualified. The 14 held-out Popol Vuh windows did not supply 16 distinct choices. Uniform tie-breaking was averaged analytically.

| Ranking method | First choice |
|---|---:|
| Random expectation | 6.25% |
| Weighted word overlap | 43.23% |
| Shared neural encoder | 40.84% |
| Equal sum of standardized neural and overlap scores | **47.44%** |

The hybrid improved by 4.21 percentage points over word overlap. [Raw results](continuation.json). The held-out test uses the shared encoder learned alongside the passage adapters. It never looks up an answer by the held-out passage ID. It does not isolate the value of peer updates. Nearby training passages can share context. The actual app uses a separate full-corpus fit, quantized vectors, full windows, source filters and a different ranking formula. There is no measured open-question accuracy.

## Sensory alignment

32 words × 100 training cases per input type gave 3,200 paired observations. Another 24 per word, 768 pairs, used separate font files and voice configurations. The voice variants share the same speech synthesizer. Class identities were known during training. Scores use the quantized networks. [Raw results](sensors.json) · [Configurations](fonts.json)

| Input | Top one correct |
|---|---:|
| Random expectation | 3.13% |
| Printed word | 763/768 (99.35%) |
| Synthesized word | 768/768 (100%) |
| Matching image and audio | 768/768 (100%) |
| Conflicting pair, scored against image label | 283/768 (36.85%) |

Rolling either modality forward by 24 positions changed its target to a different word and reduced its original-label accuracy to zero. Blindly averaging conflicting inputs still yielded 480 predictions above the 0.60 score threshold. The browser blocks label disagreements before combining vectors. Scores do not establish robustness on photos, handwriting, spontaneous speech, unknown words or real-world sounds. Fusion has no demonstrated advantage over audio alone here.

## Extract generation

The desktop reader includes 114,688 trainable parameters in a rank-eight decoder cross-attention adapter for FLAN-T5-small. Training used 1,274 automatically constructed examples drawn across all 22 groups. The test used 132 other windows with a cue word and requested exactly 14 consecutive words beginning with that cue. These windows were separate for adapter training, while the final retrieval index includes all windows. [Raw results](reader.json)

| Check | Frozen baseline | Tuned adapter |
|---|---:|---:|
| Exact 14-word target | 0/132 | 9/132 |
| At least six words matching a continuous source span at the cue | 0/132 | 101/132 |

A simple string slice can solve this copy task exactly. The adapter tests constrained generation. Only outputs passing the relaxed source check are displayed. A verified span can still be irrelevant or misleading.

## Functional checks

- The numerical graph test confirmed that a local loss sends gradients to both peers and that detaching their outputs stops those gradients.
- Chromium at 390 px width and desktop size ran free prompts, comparisons, follow-ups, a Bible reference, absent terms and all five pairs of bundled inputs. The browser recognized every sample and blocked contradictory words.
- One initial prompt about the ark incorrectly produced Solomon from a passage about a house. This edition uses “ship” in the flood story. We added an explicit clarification and extra name checking after observing the failure. Selecting the flood story then returned Noah in the desktop test. This is a regression check on a known issue, not independent evidence of ambiguity resolution.
