#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=2
python prepare.py | tee results/prepare.log
python -u train.py | tee results/train.log
python -u graph.py | tee results/graph.log
python -u mixed.py | tee results/mixed.log
export OPENBLAS_NUM_THREADS=1
python -u assess.py | tee results/assess.log
python uncertainty.py | tee results/paired.log
python export.py
node check.cjs | tee results/browser.log
python -u verify.py | tee results/verified.log
