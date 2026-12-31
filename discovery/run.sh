#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python prepare.py | tee prep.log
node --max-old-space-size=2800 prepare.cjs | tee -a prep.log
python raw.py
node mention-data.cjs
python -u train.py | tee train.log
python -u mention.py | tee mention.log
node auto.cjs
{
 python -u infer.py
 node cluster.cjs
 python score.py
 node test.cjs
} | tee final.log
node novel.cjs | tee novel.log
python build.py
