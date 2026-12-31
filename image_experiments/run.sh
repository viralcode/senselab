#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for name in mnist fashion; do
  (for seed in 11 22 33; do python -u train.py "$name" peer "$seed"; done) > "${name}.log" 2>&1 &
  (for seed in 11 22 33; do python -u train.py "$name" own "$seed"; done) > "${name}_own.log" 2>&1 &
done
wait
