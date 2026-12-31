# Next-word prediction results

All six settings use the same final word model. The test uses 14,480 unseen 64-word windows from 22 collections. For perplexity, each of the 912,240 predictions receives the true preceding words, with state reset at each window. The accuracy column measures only word 33 given the first 32 words. The test allows 12,288 outcomes, including a single unknown symbol. Lower perplexity means greater probability assigned to the observed next word.

| Setting | Perplexity ↓ | Word 33 correct | Accuracy ↑ |
|---|---:|---:|---:|
| LSTM only | 101.511 | 3,230 | 22.31% |
| Fixed memory vote | 90.840 | 3,572 | 24.67% |
| Shared gate | 87.378 | 3,618 | 24.99% |
| Isolated networks | 86.639 | 3,663 | 25.30% |
| Connected networks | 86.464 | 3,673 | 25.37% |
| Connected, peer path disabled at test | 87.451 | 3,630 | 25.07% |

The memory index returned at least one match for 760,865 positions (83.4%). Turning memory on changed the highest-ranked word at 2,815 of the 14,480 midpoints. Disabling only the peer path after linked training changed 722 midpoint decisions.

The fixed vote assigns a total of 20% probability to retrieved candidates whenever a match exists. The shared gate learns how to distribute mass using one set of parameters. Isolated networks have individual parameters and see the same routes and agreement features, but exchange no hidden activations. They still compete in a shared normalized prediction. The linked model additionally mixes hidden activations before reading out each vote. The last control keeps its trained weights and removes that mixing at inference.

## Paired comparisons

The table compares the linked model to each alternative. Values are percent changes, with negative values indicating lower perplexity for the linked model. Approximate 95% intervals resample whole held-out blocks within each collection 4,000 times. They are conditional on the models, split, and corpus. They do not cover training variation or other domains.

| Compared with | Relative change | Interval |
|---|---:|---:|
| LSTM only | -14.8230% | -15.4415% to -14.2256% |
| Fixed memory vote | -4.8167% | -4.9531% to -4.6856% |
| Shared gate | -1.0460% | -1.1198% to -0.9790% |
| Isolated networks | -0.2017% | -0.2255% to -0.1792% |
| Connected, peer path disabled at test | -1.1289% | -1.1530% to -1.1040% |

## Variation across the corpus

The Mahabharata dominates the corpus. The row for each work uses the same model, with the specified subset of test windows. Interpret small groups cautiously. See [source labels](../readings/README.md) for edition details.

| Collection | Windows | Base perplexity | Isolated | Linked |
|---|---:|---:|---:|---:|
| bible | 2,360 | 74.91 | 56.87 | 56.65 |
| quran | 492 | 118.37 | 92.36 | 92.10 |
| gita | 61 | 403.74 | 393.43 | 393.48 |
| upanishads | 52 | 174.72 | 151.71 | 150.97 |
| dhp | 41 | 161.60 | 88.34 | 87.40 |
| tao | 31 | 198.73 | 194.20 | 193.96 |
| analects | 94 | 143.92 | 134.65 | 134.66 |
| vedas | 50 | 277.81 | 263.92 | 263.93 |
| avesta | 50 | 91.01 | 40.42 | 39.88 |
| buddha | 211 | 242.57 | 229.41 | 229.16 |
| hebraic | 450 | 159.55 | 146.75 | 146.55 |
| mormon | 840 | 54.53 | 42.77 | 42.66 |
| ramayana | 1,052 | 291.73 | 272.51 | 272.46 |
| maha | 7,560 | 89.08 | 77.75 | 77.62 |
| egypt | 190 | 118.68 | 102.43 | 102.39 |
| popol | 22 | 176.19 | 175.51 | 175.78 |
| table | 20 | 139.40 | 140.53 | 140.49 |
| rumi | 31 | 217.11 | 215.97 | 216.23 |
| enoch | 121 | 86.66 | 81.96 | 81.89 |
| confessions | 351 | 178.60 | 170.59 | 170.47 |
| imitation | 191 | 167.78 | 159.56 | 159.39 |
| carus | 210 | 146.17 | 130.34 | 130.22 |

## Unedited generations

Each model continues the same input for 24 words. Sampling uses seed 17, temperature 0.72, top 32 and the default filtering rules. These illustrative prompts were chosen during development. The results can be disjointed or closely match the corpus. The comparisons measure no factual accuracy.

### When the light of the sun

**Linked** · is beheld by yogins by their mental eye and the mind is the intellect to be the cause of all the worlds who is

**Base** · is his name and it is he who is a lion in the form of the wind the god of the earth has not

### The wise man

**Linked** · who is regarded as an enemy in the world to come to the world in the records which had been found by the good

**Base** · who knows that the man who has no knowledge to be a man who does not find a wise man he who has the

### In the beginning

**Linked** · of the reign of the judges over the earth and it came to pass that the lord had called to the king and said

**Base** · of the land of nephi and all the people of the earth and the other and the children of the lord and their souls

### Let us seek

**Linked** · to hear this that we may have to be the great god of the father and of the son and the son of man

**Base** · to hear this is my name to the lord i will give you to a woman in the day of the lord in the

### When the king returned

**Linked** · to his own place so the people of the earth and the king of the lamanites had taken away his tabernacle and brought him

**Base** · to his city and went to the city and said to him i will have a king over israel i will not enter into

### What is the meaning of life

**Linked** · and all the vedic world the blessed one said i shall tell thee what is good and what is thy own is not a

**Base** · and who is the most holy one who is called the creator of the soul of the world the great god of all things

### He who loves his neighbor

**Linked** · and every man teach his words he is the master of the deities he who is the puissant one and the same one is

**Base** · and to his own heart and who is the son of god who is dead he who is he who has a disciple who
