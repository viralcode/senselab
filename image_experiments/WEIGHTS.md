# Image experience networks
Jijo John ([jijojohn.me](https://jijojohn.me))

The two trained checkpoints are from seed 11. Each contains 60,000 four-unit networks, train-set search keys, PCA components and the centering vector. Together these implement the image classifiers. Audio is a separate retrieval experiment included with the replication code. The large parameter count is a cost of assigning a network to every picture.

From the extracted folder with Python 3.12, run these commands.

    python -m pip install -r requirements.txt
    python classify.py my_digit.png
    python classify.py clothing.png --task fashion

Supply a tightly cropped, centered grayscale image of one object against a dark background. Add --invert for black ink on white paper. Input is resized to 28 by 28. For a handwritten digit allow a margin of about four pixels on each side after resizing. The scores are softmax outputs and can be overconfident on unfamiliar inputs. Only the ten classes of the selected dataset are supported.

Checkpoints use NumPy float32 matrices. No remote server or data download is needed for prediction after dependency installation. To load the weights use numpy.load with allow_pickle=False. For retraining, see the image_experiments directory of the replication archive. You can copy the two .npz files to its results folder to use them there.

Sources include MNIST by Y. LeCun, C. Cortes and C.J.C. Burges (https://keras.io/api/datasets/mnist/) and Fashion-MNIST by H. Xiao, K. Rasul and R. Vollgraf (https://github.com/zalandoresearch/fashion-mnist). The files contain derived representations of the training images. These models are research prototypes.
