# Sense Lab · Learning links between speech and handwriting

From the repository root run `python scripts/restore.py` before working with the saved training files.

Jijo John ([jijojohn.me](https://jijojohn.me))


This experiment asks a narrow question. Suppose someone says “zero” while you see three digits. No one points out the answer. When similar sounds occur in other groups of pictures, can a learner infer the link? The observations are real recordings and handwritten digits, arranged into artificial scenes using labels. A pre-existing visual network already recognizes handwritten digits. Only the sound-to-image associations have to be learned.

## Main results

Accuracy averaged across six held-out speakers and three scene draws. All stages reuse the same 3,000 query recordings, not independent extra trials. Each stage includes the previous stage's observations. Percentages are rounded.

| Scenes per fit | Spoken digit, ten classes | Match among three pictures | Three-way simple vote | Three-way correct pair supplied |
|---:|---:|---:|---:|---:|
| 10 | 19.6% | 49.5% | 38.6% | 71.1% |
| 50 | 49.1% | 76.9% | 71.3% | 87.2% |
| 250 | 78.6% | 90.4% | 91.1% | 91.6% |
| 1,000 | 82.1% | 92.3% | 92.7% | 92.7% |
| 2,500 | 82.6% | 92.4% | 93.1% | 93.2% |

Final three-choice performance with scrambled training scenes was 31.9%, close to the 33.3% chance level. Ten-way identification with scrambled scenes was 10.0%. Reading out the most likely picture from the first ten stored scenes improved from 25.0% to 88.9% as new observations were added. That last number concerns old training memories, not generalization. First-stage one-example-per-class performance was weak. In the ten-way task explicit pairing achieved 46.3% with one example of each digit.

The result supports learning from weak supervision. The voting comparison is slightly better at the largest sizes. Training exposure, graph size and the number of optimization steps all grow over time. The experiment cannot separate their effects. Scores differ by speaker. Final ten-way accuracy ranges from 66.3% to 94.9% across six people. Neither one-shot acquisition of a new object category nor human-like understanding follows from this study.

## Try the trained model

Use Python 3.12 in an extracted copy. No download of the source datasets is needed after the dependencies are installed.

    python -m pip install -r requirements.txt
    python hear.py example.wav
    python checks.py

The example is “zero” from george, a speaker excluded from the supplied checkpoint. Try a quiet, tightly trimmed mono WAV of one English digit. The script resamples to 8 kHz. It returns the three highest relative scores, which are not calibrated probabilities. The compact app replays stored predictions. The Python checkpoint accepts new recordings locally. No images are needed for that inference step.

## How the updates work

The image classifier is the earlier seed-11 model trained from 60,000 labeled MNIST images. Its 16 retrieved networks vote on every training candidate. The classifier is frozen during relationship learning. No training recording is from the test speaker. The simulator builds balanced blocks of ten sounds with randomized order. For each it samples three distinct digit classes containing the spoken class, randomizes their order and draws images without replacement. The scene builder keeps the true slot index separate for evaluation and the explicit-pair comparison.

Each observed scene has a four-unit tanh network mapping its fixed 208-dimensional acoustic feature vector to three softmax weights over candidate images. A scene stores its three visual probability vectors. Their weighted average is its current ten-dimensional meaning. The memory searches up to 32 other acoustic neighbors by cosine similarity, with softmax temperature 0.06. Its training adjacency has zero diagonal.

For scene i, let S_i be the elementwise vector 1 minus the product of (1 minus each visual vector). This soft indicator estimates which classes its images contain. If V stacks current meanings and A contains neighbor weights, the loss sums minus log(0.001 + dot(S_i, (AV)_i)). Gradients flow through the transpose of A to the other scenes' meanings, then through their softmax and both parameter matrices. The hearing features and image recognition model remain frozen. The same scene network sees one acoustic vector, so a simpler table of adjustable scores might suffice.

New scenes add new private weights. The model takes 12 full memory updates per stage, learning rate 0.45 with gradient norms clipped to 1 separately for each scene and matrix. Old memories continue to change. Recall only retrieves stored values. This algorithm still revisits old memories during learning and requires a new neighbor graph at each stage. It does not solve bounded-memory continual learning.

An unfamiliar voice is converted to a sound feature. Cosine retrieval yields ten class scores. For three-way matching the dot product of those scores and each candidate's visual distribution determines the winner. Each recording gets one matching image and two distractors from different classes. All 9,000 test images are distinct. The speech keys use a fixed cepstral transformation from the previous study. Labels create the weak supervisory structure and measure performance. The memory module never receives a transcript, filename, class label, speaker ID or the correct image index.

Controls use the same episodes and held-out recordings. Uniform averages all three candidate distributions. Vote picks a single candidate per training scene by agreement with neighboring uniform votes, then retrieves those selected values. Pointed retrieves the correct training slot's visual distribution. Shuffled permutes bags within each arrival batch before training. This is a controlled comparison with identical support counts. The earlier pilot used different samples.

## Which cue should be trusted?

A separate experiment uses four speakers for learning 2,000 ambiguous links, one for supervised calibration and one for testing. Roles rotate. The calibration speaker provides correctness labels for a regularized logistic classifier. Its features are the peak, margin and entropy of each modality plus their distribution overlap. It chooses one source when forced to decide. Fusion instead adds log audio scores to vision logits. No correctness label for the test speaker enters either method. Full images and images with the ten central rows removed are tested with both matching and randomly conflicting recordings. They are repeated conditions on the same images.

| Condition | Vision alone | Fixed fusion | Learned choice |
|---|---:|---:|---:|
| Clean image, matching voice | 97.4% | 98.9% | 98.2% |
| Clean image, conflicting voice | 97.4% | 95.9% | 95.3% |
| Masked image, matching voice | 48.6% | 76.5% | 75.8% |
| Masked image, conflicting voice | 48.6% | 39.0% | 33.8% |

With equal weight on clean and masked images and an assumed 20% mismatch rate, fixed fusion reached 83.6%, the learned choice 82.5% and a simple confidence rule 81.1%. The classifier changed its behavior with image quality but could not reliably detect false spoken clues. The assumed mixture affects the comparison. The phone demo uses a different, illustrative next-digit mismatch and a manual audio weight.

## Reproduction and audit

From a fresh copy use one BLAS thread, for example export OPENBLAS_NUM_THREADS=1 on macOS or Linux. Regeneration replaces the result files in that copy.

    python run.py 11
    python run.py 22
    python run.py 33
    python trust.py
    python evaluate.py
    python checks.py

The first three scripts refit all scene links from the supplied frozen features. Each run uses six speaker folds. With the other five checkpoints omitted for size, run all three training commands before evaluate.py. Only fold0.npz is needed for hear.py. The results directory contains all three run summaries, detailed cue decisions, per-speaker measurements and traces of learning. In CSVs, shots is the number per digit. Multiply by ten to get the total scene count. Correct mass is the mean learned weight on the true slot. Link is the fraction of scene networks whose largest weight identifies the correct slot. The match columns refer to new images and new voices.

To rebuild the features from raw files, copy ../image_experiments/results/mnist_peer11.npz into results. Run python prepare.py in the extracted project. It downloads MNIST and the recordings into data. Keep the supplied cache/trials.npz for exactly the same test choices, or remove it before evaluate.py to reconstruct it from the saved test logits and MNIST. The site directory includes the runnable browser experience. The site shows 60 selected examples (the first filename for each digit and speaker), one seed and the earlier five-pair demonstration. Its visual percentages are scores normalized across the three displayed choices. Run python examples.py site to rebuild the assets with FFmpeg after downloading the original data. Start a static web server in that directory for local development. The user-facing hosted demo avoids opening local HTML on phones.

## Credits and related work

This is an exploratory follow-up, separate from the agreement manuscript.

- Handwritten images from MNIST, Y. LeCun, C. Cortes and C. J. C. Burges, https://keras.io/api/datasets/mnist/ . Some displayed images have ten middle rows removed.
- Free Spoken Digit Dataset v1.0.10, Zohar Jackson and contributors, https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10 . Source audio and derived audio features and clips are provided under CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ . WAV files are unchanged. MP3 copies add silence and resampling. example.wav is 0_george_0.wav. Each site's case data lists its two original filenames.
- C. Yu and L. B. Smith, Rapid word learning under uncertainty via cross-situational statistics, Psychological Science, 2007. https://pubmed.ncbi.nlm.nih.gov/17576281/
- L. Nortje and H. Kamper, Direct Multimodal Few-Shot Learning of Speech and Images, Interspeech, 2021. https://www.isca-archive.org/interspeech_2021/nortje21_interspeech.html
