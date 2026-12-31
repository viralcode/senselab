# Image and sound experiments

From the repository root run `python scripts/restore.py` before working with the saved training files.
Jijo John ([jijojohn.me](https://jijojohn.me))

Sections 9 and 10 of the paper report the image experiments. The cross-modal study below is an exploratory extension outside the paper.

## Reproduce

Python 3.12, CPU. Use a fresh copy of this directory to avoid overwriting the archived results. Allow several GB of RAM and at least 1 GB free disk space. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=2 before invoking Python. The download script retrieves public datasets. Raw source images and sound archives are not needed to inspect the saved results.

    python -m pip install -r requirements.txt
    python dataio.py mnist fashion
    bash run.sh
    python baselines.py mnist
    python baselines.py fashion
    python analyze.py
    python checks_large.py
    python senses.py
    python demo.py

On machines with less memory, replace bash run.sh with sequential calls to python train.py TASK MODE SEED using both mnist and fashion, peer and own, and seeds 11, 22 and 33. Each script uses the paths relative to its own directory. Checkpoints are produced for seed 11. The results folder contains the two peer checkpoints ready for prediction. Numerical differences in PCA, neighbor ties or optimized math libraries can affect the last digits. Recompute the neighbor index before reproducing the image results. Run analyze.py after all runs finish.

## Image tests

One tiny network per training example, two hidden units for six epochs and four afterward. For training, a model retrieves 16 nearest examples using normalized 48-dimensional PCA features. A member receives a gradient whenever it appears in the retrieved set, including on its owner's query. Each forward pass pools logits, then uses a single supervised cross-entropy. The gradient is summed over all routed queries once per epoch. The own control minimizes the individual loss on the owner's image alone, and uses the same 16-way pooling at test time. Both methods train with Adam on summed gradients. Differences therefore mix training exposure, objective and interactions. PCA is fitted only on each training split. Seeds change neural initialization and minibatch order, with fixed retrieval. The final model uses epoch 36. Test metrics at earlier epochs were inspected.

See results/summary.csv for final accuracy and the per-run CSVs for learning curves. The .npy files are test logits or vote counts in dataset order. report.txt contains image-level paired bootstrap intervals in percentage points over the three-seed mean. These intervals exclude uncertainty over alternative training sets. The primary accuracy controls are a shared network with 64 tanh units, a linear classifier, and neighbor votes. The graph has 13,920,000 parameters plus keys versus 3,786 in the shared MLP. Results do not show a general advantage. results/adapt.csv is a separate query-time experiment on the head weights only, starting from the seed 11 peer checkpoint. The hidden matrices and retrieval keys remain fixed. The full adaptation formula is in the paper. The software checks explicit updates on 32 cases, directional derivatives on a tiny problem, and the affected neighbor set after a label change.

## Sound and vision pilot

The visual system first learns from 60,000 labeled MNIST images. The audio system uses a fixed cepstral representation with 13 coefficients, summarized in eight time windows. No speech model was pretrained. For each of six held-out speakers, link 1, 5 or 25 recordings per digit from other speakers to randomly selected training images of the same digit. Balance the five available speakers at 5 and 25 shots. The sound keys retrieve a weighted average of the paired training images' predicted distributions, using softmax over cosine similarities divided by 0.06. For fusion add log(audio distribution + 0.000001) to the visual logits. We do not update audio weights or train a joint audio-visual encoder. The pairing mechanism uses labels to simulate a teacher pointing. No true pointing, language learning or discovery of categories is demonstrated.

Each of the 3,000 recordings is evaluated once per condition against a unique MNIST test image matched by digit. For masking, set rows 9 through 18 to zero (zero-based). Conflict uses the same speaker saying the next digit modulo ten. This deterministic mismatch is an artificial stress test. Data are balanced by digit. Speakers rotate through support and evaluation roles in separate folds, so these are not 3,000 independent people. Results are conditional on the sampled pairs, severe mask, hand-selected fusion rule and six speakers. The support draws across shot counts differ. No independent test set was reserved for the protocol.

| Sound-image pairs per digit | Masked alone | Sound alone | Both masked | Conflict masked | Clean alone | Both clean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 48.60% | 44.47% | 65.07% | 31.20% | 97.40% | 97.90% |
| 5 | 48.60% | 70.63% | 73.53% | 33.20% | 97.40% | 98.83% |
| 25 | 48.60% | 81.23% | 74.87% | 35.97% | 97.40% | 98.93% |

Five pairs per digit means 50 linked examples per fold. Combined accuracy at five pairs beats both inputs on average for the masked test, although sound alone beats fusion for some speakers. At 25 pairs the masked image hurts the stronger audio system. This is evidence that a fixed rule can overweight a damaged cue. The next research question is how to estimate reliability without using the test label. See results/senses.csv for test indices and predictions, senses.log for speaker breakdowns, and results/cues.npz for five-pair logits and probabilities. The HTML viewer presents 60 examples with original audio and recomputes fusion interactively.

## Data and related work

- Y. LeCun, C. Cortes and C. J. C. Burges, MNIST. https://keras.io/api/datasets/mnist/
- H. Xiao, K. Rasul and R. Vollgraf, Fashion-MNIST. https://arxiv.org/abs/1708.07747
- Z. Jackson and contributors, Free Spoken Digit Dataset v1.0.10. https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10 . Audio is available under CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ . Original audio in the viewer is unchanged. This experiment uses a speaker-held-out split rather than the usual recording-index split.
- L. Nortje and H. Kamper, Direct Multimodal Few-Shot Learning of Speech and Images, Interspeech 2021. https://www.isca-archive.org/interspeech_2021/nortje21_interspeech.html . That work addresses a related but different matching task. The present pilot does not claim priority or compare scores with that task.
