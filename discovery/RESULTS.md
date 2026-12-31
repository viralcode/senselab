# Results and limits

**Connected networks improved nearest-neighbor matching over isolated networks. Word matching remained stronger on that metric when entity spans were supplied.** Neither automatic extraction nor general semantic understanding is solved.

## Wikipedia sentences

The validation pool contains 11,200 sentences across 16 reference relations absent from the 64 training relations. For each sentence, we retrieve the closest other sentence in the pool and check whether the reference relation is the same. Random selection would match 6.24% of the time. This is a retrieval metric, not a measure of whether the relationship was correctly extracted or named. Higher adjusted Rand index (ARI) and adjusted mutual information (AMI) indicate closer agreement of the whole partition with the reference groups, after accounting for chance.

| Input | Method | Same relation at rank 1 | Groups | ARI | AMI |
|---|---|---:|---:|---:|---:|
| Marked | Words | 72.69% | 443 | .212 | .424 |
| Marked | Isolated neural | 62.26% | 25 | .202 | .391 |
| Marked | Connected neural | 69.35% | 51 | .195 | .402 |
| Marked | Connected, messages cut at inference | 60.09% | 24 | .201 | .375 |
| Marked | Equal word and neural mix | 72.18% | 57 | .202 | .436 |
| Automatic | Words | 59.34% | 842 | .176 | .348 |
| Automatic | Isolated neural | 50.20% | 17 | .207 | .332 |
| Automatic | Connected neural | 57.66% | 32 | .223 | .364 |
| Automatic | Equal word and neural mix | 59.92% | 46 | .201 | .374 |

The marked connected model matched 7,767 queries, versus 6,973 for isolated networks and 8,141 for lexical retrieval. Excluding neighbors with the same normalized intervening phrase reduced connected matching to 63.44%. This filter cannot exclude all paraphrases or duplicates. The connected model's marked-input ARI was slightly lower than the isolated model's. Improved retrieval need not improve clustering.

**The main failure is selecting the right pair.** Automatic selection recovered both exact marked spans in order for only 565/11,200 sentences (5.04%). Ignoring order, it recovered 664/11,200 (5.93%). Sentences can contain several valid pairs. The automatic scores compare the original sentence labels even when a different pair was chosen. They can reward topic similarity alone. The automatic model and hybrid comparison were exploratory additions. Each training condition has one seed. No claim of statistical superiority is made.

The first evaluation mistakenly let a sparse baseline modify a shared feature buffer. The reported numbers come from the corrected rerun with independent arrays. [Final log](final.log) · [All metrics](metrics.json) · [Assignments](assignments.npz)

## Invented expressions

[novel.cjs](novel.cjs) generates 100 small collections, each with eight nonce verbs, four intended pairs of verbs and one distinct probe example per verb. Two training examples per verb supply the overlap evidence. The probe pairs do not share entity names. A hit means their two rows end up in the same group. There are 400 intended joins and 1,200 possible cross-pair false joins. These are controlled examples, with entities marked explicitly. They do not establish word meanings.

| Setting | Intended joins | False joins |
|---|---:|---:|
| Fitting disabled | 1/400 | 3/1,200 |
| Only one shared ordered pair | 1/400 | 3/1,200 |
| Two shared ordered pairs | 400/400 | 0/1,200 |
| Two shared pairs pointing at the wrong partner | 0/400 | 400/1,200 |
| Two shared pairs, hybrid similarity | 400/400 | 0/1,200 |

The examples deliberately satisfy or violate the two-pair rule used to build training edges. A direct overlap rule would also identify the intended links in the clean condition. The misleading case shows why evidence about shared entities cannot establish synonymy. For example, a person can both own and repair the same vehicle. [Machine-readable results](novel.json)
