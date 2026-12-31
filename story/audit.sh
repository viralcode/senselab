#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python prepare.py
python topics.py
node routes.cjs
python weights.py restore
python evaluate.py --check
python verify.py
node test.cjs
