#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -f data/speech.tgz ];then python fetch.py;fi
echo '6b74f3901214cb2c2934e98196829835  data/speech.tgz'|md5sum -c -
python preprocess.py
cp data/speech.npz data/digits.npz
python words.py
python prepare.py
node speech.cjs
python summary.py
python examples.py
