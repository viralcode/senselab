# Sense Lab | Speech, memory and claim verification

Jijo John ([jijojohn.me](https://jijojohn.me))


## First run

Choose a sample or a short recording of one English digit. Tap **Run network**. The top three scores belong to the experience model. The **Check a claim** menu lets you make a different claim about the same waveform. **Compare models** shows the separate Transformer and the equal average of the models’ ten scores. The client computes all of these values locally. The training examples’ output vectors are cached. The test answers never enter the numerical prediction functions. The app loads the answer key after prediction to mark a sample correct or incorrect. On-device testing does not change weights.

For the included offline models, use Python 3.12 with NumPy and SciPy. Run these commands in the extracted directory.

    python predict.py web/model/0.wav
    python audit.py
    python make_web.py
    python -m http.server 8080 --bind 127.0.0.1 --directory web

Open http://127.0.0.1:8080/trained.html in a modern browser. The Python prediction script uses the experience model. The browser runs the full comparison. The small Python audit checks the stored predictions and replays 30 WAV files through the compact experience model. To regenerate every prediction from training, follow the replication instructions below.

## Spoken digits

I used the ten digit words from Google Speech Commands v0.02, with the official speaker-disjoint partitions. Of 38,908 digit clips, the original training partition contained 31,158. Removing 673 repeated feature vectors left 30,485 distinct experiences from 2,032 speaker IDs. The 3,643 validation recordings come from 246 other IDs and the 4,107 test clips from 241 additional IDs. Neither waveform file hashes nor identical features crossed partitions. Official validation and test sets retain repetitions within a split. The focus is generalization to unseen speaker IDs on this collection. This task does not measure open-ended language comprehension.

During training each recording was assigned a different MNIST training image of the same digit using labels. Its target was the frozen visual model’s ten soft scores. This simulates a teacher pointing to a matching image. The image model’s highest score agreed with the intended pairing in 30,442 of 30,485 cases. Audio alone was used at test time. The classifier cannot reject arbitrary sounds reliably.

| Audio model | Correct out of 4,107 | Accuracy |
|---|---:|---:|
| Experience model with 60 examples | 2,354 | 57.32% |
| Full experience model | 3,587 | 87.34% |
| Stop updates between experience networks | 3,565 | 86.80% |
| Experience networks without digit belief networks | 3,676 | 89.51% |
| Weighted vote from the six nearest image targets | 3,677 | 89.53% |
| Shared 128-unit network | 3,620 | 88.14% |
| Dense network with 39,762 parameters | 3,670 | 89.36% |
| Transformer with 40,186 parameters | 3,736 | 90.97% |
| Equal average of full model and dense network | 3,715 | 90.46% |
| Equal average of full model and Transformer | 3,762 | 91.60% |

All models used the same 208 acoustic features. The small control used the first 60 training rows in the seeded order, covering all classes. The older six-speaker demo used a different dataset. The shared 128-unit scikit-learn MLP used the top image label and stopped at a fixed 35 epochs before convergence. The Transformer and comparably sized dense model used the same soft targets, data order, AdamW schedule and 18 epochs. Attention operated on eight time windows, each with 13 cepstral coefficients and their 13 centered versions. Two pre-normalization encoder blocks used four attention heads, width 48 and feed-forward width 96. The combination averages output probabilities after separate training. No Transformer gradients flow into the memories.

The hybrid exceeded the original by 4.26 percentage points (95% paired speaker bootstrap interval 3.44 to 5.16). Its 0.63 point advantage over the Transformer alone had an interval of −0.13 to 1.38. Compared with the equally weighted dense hybrid the gain was 1.14 points (0.55 to 1.77). Allowing cross-experience updates added 0.54 points (−0.06 to 1.14). The belief layer reduced accuracy by 2.17 points relative to the retrained model without it. These are exploratory results from one seed. The extensions were developed after seeing the initial test results. The 10,000 paired speaker resamples reflect test speaker variation, excluding training variation, multiple comparisons and design selection. A new corpus or independent speakers and repeated training runs would give stronger evidence.

## Checking a claim

The trained experience model stays fixed. I fit the claim networks on 2,905 original validation clips from 196 speakers, reserving 738 clips from 50 speakers for development. Test speakers remain separate. Every clip creates ten claims, one correct and nine incorrect. Each recording contributes equal total training weight to its positive and negative cases.

Each network has six inputs, 12 hidden tanh units and one logit. The support network sees the proposed digit’s final score, pooled score, memory vote fraction, weighted vote, highest supporting similarity (floored at zero) and best similarity overall. The contradiction network sees those features for the strongest rival digit. Each receives its own supervised loss plus a shared loss through the difference between their logits. This trains the pair jointly. It cannot infer deception or intent. No claim training gradients flow back into the original speech model.

| Method | Accept true | Reject false | Balanced accuracy | Reject strongest false |
|---|---:|---:|---:|---:|
| Threshold on the original score, chosen on development data | 92.62% | 96.52% | 94.57% | 77.04% |
| Support alone | 93.79% | 96.62% | 95.20% | 81.81% |
| Contradiction alone | 91.82% | 92.71% | 92.27% | 86.80% |
| Joint decision | 93.30% | 96.96% | 95.13% | 84.37% |

The pair accepted 3,832 of 4,107 true claims and rejected 35,839 of 36,963 false claims. These are repeated hypotheses on the same 4,107 clips. Balanced accuracy averages the two rates. For the most difficult comparison we take the highest-scoring wrong digit under the original model for each clip. The pair rejects more of these than support alone, while its overall balanced accuracy is effectively tied (difference −0.07 points, interval −0.28 to 0.13). The separate scores can both be high or both low. The binary test threshold is 0.5 on sigmoid(support logit minus contradiction logit). The UI adds an illustrative uncertainty band between 0.35 and 0.65 covering 94 true and 718 false test claims. Scores are uncalibrated. More than one digit can pass an independent check.

## Replication

On Linux use Python 3.12, Node 24, g++, curl and the dependencies in requirements.txt. This run used CPU PyTorch 2.8.0+cpu. For a CPU installation use the corresponding PyTorch CPU wheel index. In a fresh copy, run the following with several GB of available storage.

    python -m pip install -r requirements.txt
    bash run.sh

The script downloads the original 2.43 GB archive and verifies its MD5. It rebuilds features, trains all models, evaluates, exports browser files and runs checks. The script writes new local outputs. Keep a separate copy for comparison. Frozen image predictions in teacher.npz come from the prior MNIST experience graph, seed 11. Reproducing the speech results requires only those predictions. They were produced by the earlier Sense Lab prepare.py using the training images and their 16 nearest visual keys. Random order and pairing use seed 1027. Results can vary with numerical libraries and hardware.

The original Teach live network.js is unchanged. Each pass presents the same order once. A second presentation opens two extra hidden units per memory for a total of four. Ten four-unit digit networks modify pooled scores. Retrieval uses fixed cosine similarity, the top six, temperature 0.095 and a neutral key with similarity 0.48. Each lesson takes ten steps with local replay. Training uses backpropagation within networks and through pooled scores to nearby memories. The indexed implementation precomputes the neighbors available at each insertion, checks that future examples are excluded, and compares the first 100 predictions exactly against the unaccelerated implementation. direct.cjs blocks incoming gradients from other examples while retaining pooling and replay. It is a diagnostic modification of the update rule and does not optimize the original objective. The vote baseline averages image targets using the same six neighbors. The earlier split and teacher files are in manifest.csv and teacher.npz.

The full model has 26,591,320 trainable scalar weights. The separate SenseLab-Weights.npz contains the full double-precision checkpoint. K holds keys, W and V are the two matrices per memory, Z holds their fixed outputs, B and C hold the digit network matrices. The counts array stores digit ID and training exposures. All memory widths are four and exposure counts are two. The two identical targets per row imply final evidence 1.92 times the normalized target. The included speech-model.npz caches K, Z, B and C in float32 for inference. Its predicted classes matched the training implementation on all 7,750 validation and test recordings. Browser comparison checks cover 30 randomly sampled clips and 300 claims. The audio samples include mistakes. The raw test labels appear in clips.json for grading.

predictions.csv and metrics.json hold the original comparisons. extra-predictions.npz stores additional test scores in test row order. claim-scores.npz uses validation then test row order, as in predictions.csv. The .pt files contain PyTorch state dictionaries. The web/model directory contains portable verifier and attention weights. The logs document the original runs.

## Credits

Pete Warden, [Speech Commands v0.02](https://arxiv.org/abs/1804.03209), 2018, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 30 WAV samples are unmodified and renamed. Original names are in web/model/clips.json. The features are derived by resampling, trimming, cepstral analysis and normalization. Dataset documentation and license are included. Handwriting labels and model outputs derive from MNIST by Yann LeCun, Corinna Cortes and Christopher Burges. No private phone lessons were used.
