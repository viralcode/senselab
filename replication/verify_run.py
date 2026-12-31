"""Recompute a sample or the complete study, keeping reference files untouched."""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
import pandas as pd
import checks, factorial
base=Path(__file__).resolve().parent
def compare(table, name, seed=None):
    reference=pd.read_csv(base/'results'/name)
    if seed is not None:
        reference=reference.loc[reference.seed==seed].reset_index(drop=True)
    pd.testing.assert_frame_equal(reference,table,check_exact=False,rtol=1e-7,atol=1e-9)
    print("Matched",name,len(table),"rows",flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    checks.check()
    if not args.full:
        compare(pd.DataFrame(factorial.one((100,4))),'rot.csv',100)
        print("Sample passed. Use --full to regenerate all experiments.")
        return
    out=Path(tempfile.mkdtemp(prefix='rerun-',dir=base))
    print('New outputs in',out,flush=True)
    for script in ['factorial','ambiguity','freeze','holdout','capacity','linear','strength','confirm']:
        print('Running',script,flush=True)
        subprocess.run([sys.executable,str(base/(script+'.py')),'--jobs',str(args.jobs),'--out',str(out)],check=True)
    for name in ['rot.csv','twist.csv','ambiguity.csv','freeze.csv','holdout.csv','capacity.csv','linear.csv','strength.csv','confirm.csv']:
        compare(pd.read_csv(out/name),name)
    with (out/'report.txt').open('w') as f:
        subprocess.run([sys.executable,str(base/'report.py'),str(out)],check=True,stdout=f)
    subprocess.run([sys.executable,str(base/'figures.py'),str(out)],check=True)
    with (out/'sweep.txt').open('w') as f:
        subprocess.run([sys.executable,str(base/'sweep_report.py'),str(out)],check=True,stdout=f)
    print('Full check passed. See',out/'report.txt')
if __name__=='__main__':
    main()
