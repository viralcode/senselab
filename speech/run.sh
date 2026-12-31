#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p data
if [ ! -e data/speech.tgz ]; then python fetch.py; fi
printf '%s  %s\n' 6b74f3901214cb2c2934e98196829835 data/speech.tgz | md5sum -c -
python preprocess.py
OPENBLAS_NUM_THREADS=4 python build.py
node small.cjs
python compare.py
for variant in episodes direct beliefs; do
    node --max-old-space-size=3000 train.cjs "$variant"
done
python report.py
OPENBLAS_NUM_THREADS=3 python export.py web/model
python claims.py
python attention.py
python export_attention.py
python extensions.py
node check.cjs web
python audit.py
