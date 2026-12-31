"""Check two selected nonzero agreement strengths on fresh nonlinear worlds."""
import strength as s
import multiprocessing as mp, argparse
from pathlib import Path
import pandas as pd
def one(seed):
    s.WEIGHTS=(0.,.03,1.)
    return s.run((seed,0.))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('rerun'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        s.m.write_csv(args.out/'confirm.csv',[r for block in pool.map(one,range(250,300)) for r in block])
