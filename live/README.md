# Sense Lab • Teach live
Jijo John ([jijojohn.me](https://jijojohn.me))


## What is live?

- **Teach live** starts without learned associations. Every tap on a picture supplies a training target and runs ten optimization steps in the browser. The speaker, answer index, filenames and true spoken digit are absent from the network API. Tap any image to teach it, including a wrong answer. Undo removes the last lesson. Reset deletes the local history after confirmation. Only the lesson sequence and current case index are persisted. The browser reconstructs the same weights by replaying those taps from deterministic initialization. Save a JSON backup before clearing site data, changing devices or leaving private browsing. Each history supports up to 1,000 lessons. The site does not send lesson data to a training server.
- **Replay** shows saved scores of the earlier three-choice experiment at five training stages. The earlier match message compares the user's choice against a known answer. Changing stages or tapping options here does not train anything.
- **Sight + sound** uses earlier stored sensory scores and a formula for combining them. The audio slider recomputes that formula. This tab does not use the weights trained in Teach live.

## How the model works

The inputs are real fixed recordings, their 208-dimensional cepstral feature vectors, and the frozen neural image recognizer's predictions on 180 pictures. No microphone, transcription model or new image classifier runs on the phone. In Teach live the full ten-class image probability vector from the selected image becomes a soft target. The classifier's top digit was correct for 59 of the 60 corresponding target images. A misread image can therefore teach an unintended class.

The first lesson for an audio example creates its own neural network with two hidden units. A second lesson on the same sound activates two more. Each repeated lesson updates an evidence vector as 0.92 times its previous value plus the current target. The normalized vector becomes the training target for that recording. The factor 0.92 is a design choice, not a psychological estimate. It allows contradictory evidence to weaken a learned association.

A separate four-unit neural network is created for each digit observed as a top image prediction. It takes acoustic features and that digit's pooled evidence as inputs and adjusts that digit's score. This is a small example of the proposed belief mechanism in a closed vocabulary. It is not a general model of beliefs or a demonstration of human cognition.

Prediction retrieves up to six taught sound networks by cosine similarity. Softmax weighting has temperature 0.095 and a neutral prior key with similarity 0.48. Every taught recording network converts its stored features into ten logits. After weighted pooling, each active digit network adds its own residual at scale 0.45. Softmax turns the ten outputs into relative scores. Those scores are not calibrated probabilities.

Each tap optimizes the current recording's cross-entropy plus 0.2 times each nearby recording's replay loss. Backpropagation runs through the concept networks and the weighted pool into the selected experience networks. Learning rates are 0.15 for the concept networks and 0.58 for the experience networks. All digit networks participate, and only the local group of sound networks receives weight updates. Input similarity itself is fixed.

## Verify without the interface

Run the following in the extracted folder with a recent Node.js version. No npm install is needed.

    node check.cjs dist

The script calls the same network.js that the browser uses. It checks changes on another recording, updates to another network's hidden weights, growth of hidden units, exact replay after rebuilding and a deliberately wrong lesson followed by a correction. It then simulates a teacher picking the matching image for every scene, using the answer key solely to automate the teacher. It tests 120 different recordings from the same six speakers, two per speaker and digit, excluding both the main and conflicting audio clips in the demo. Your own taps will produce different results. The same test set is reused at every stage and across orderings.

| Scripted lessons | Correct on 120 separate clips |
|---|---:|
| 10 | 59 |
| 20 | 69 |
| 30 | 83 |
| 40 | 96 |
| 50 | 107 |
| 60 | 107 |

Ten randomized orders gave 105–110 correct. A simple weighted vote on the same features got 108. Removing the digit-specific networks got 109. This small test supports live updates and transfer to other recordings. It does not show that adding the digit-specific networks improves accuracy. In the repeated example the score for zero reached 98.5% after six identical lessons. Two conflicting selections then reduced it to 84.7% and 65.4%.

To run the interface locally, serve dist over HTTP, for example with python -m http.server 8000 --directory dist, then open http://localhost:8000. The included site is a snapshot of version 2. The mobile layout and saved updates were checked in a Chrome preview.

## File map and attribution

- dist/network.js contains forward evaluation, neighborhood selection, the gradient through both kinds of neural network and parameter updates.
- dist/lessons.js connects taps, local persistence, backups and held-out scoring. Test answers are used for measurement only. The different-voice shortcut uses the known class to select a related clip, without teaching it.
- dist/features.js contains fixed audio and image features plus the separate test features and scoring labels. dist/cases.js supplies the original replay data. prepare.py regenerates features using the prior Sense Lab research cache when run from a directory containing linklab/cache and passed the dist path.
- verified.txt is the test output.
- Images from MNIST by Y. LeCun, C. Cortes and C. J. C. Burges, https://keras.io/api/datasets/mnist/ . Some images have the center masked.
- Free Spoken Digit Dataset v1.0.10, Zohar Jackson and contributors, https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10 . Recordings, MP3 copies and derived audio features are provided under CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ . The WAVs are unchanged. MP3s add silence and resampling. Original filenames are listed in dist/cases.js.
