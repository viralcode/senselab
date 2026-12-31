"""Additional stress test. All routines see identical nonlinear worlds."""
import numpy as np
from mutual import mp, argparse, Path, write_csv, K, D, N, init, objective, predict, adapt
import experiment, mutual, linear

class Twist:
    def __init__(self,rot):
        self.R=rot
    def __getitem__(self,idx):
        return Twist(self.R[idx])

original_world, original_mv = experiment.world, experiment.mv
def act(A,x):
    if not isinstance(A,Twist):
        return original_mv(A,x)
    R=A.R
    ct=(np.trace(R,axis1=-2,axis2=-1)-1)*.5
    angle=np.arccos(ct)
    Kx=(R-np.swapaxes(R,-1,-2))/(2*np.sin(angle)[...,None,None])
    u=original_mv(Kx,x)
    cos_sq=np.maximum(0,1-(u*u).sum(axis=-1))
    theta=angle*(1+1.5*cos_sq)
    return x+np.sin(theta)[...,None]*u+(1-np.cos(theta))[...,None]*original_mv(Kx,u)

def make(seed):
    (x,y,pairs),(rot,held,T),p=original_world(seed)
    twist=Twist(rot)
    y=np.vstack([act(twist,x[:K]),act(twist[pairs[:,1]],act(twist[pairs[:,0]],x[K:]))])
    assert np.max(np.abs(np.linalg.norm(y,axis=1)-1))<1e-10
    return (x,y,pairs),(twist,held,T),p

def run(seed):
    # Substitute only the data generator and scoring operator in this worker.
    for module in (experiment,mutual,linear):
        module.world=make
        module.mv=act
    records=[mutual.measure(seed,mode) for mode in ('mutual','blocked','equal')]
    records.extend([mutual.baseline(seed),dict(linear.run(seed),mode='linear')])
    return records,mutual.trials(seed,4,'equal')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--out',type=Path,default=Path('rerun'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with mp.Pool(args.jobs) as pool:
        blocks=pool.map(run,range(150,200),chunksize=1)
    write_csv(args.out/'twist.csv',[r for a,_ in blocks for r in a])
    write_csv(args.out/'twist_adapt.csv',[r for _,b in blocks for r in b])
