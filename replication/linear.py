"""Six linear residuals trained end to end on the same stream as the graph."""
from experiment import world, mv, K, D, N, STEPS, LR
from mutual import write_csv
import numpy as np
from pathlib import Path
import argparse, multiprocessing as mp

def run(seed):
    (x,y,pairs),(rot,held,T),_=world(seed)
    W=np.zeros((K,D,D))
    m=W.copy()
    v=W.copy()
    t=0
    for n in range(1,N+1):
        first=np.r_[np.arange(min(n,K)),pairs[:max(0,n-K),0]]
        second=pairs[:max(0,n-K),1]
        for _ in range(STEPS):
            z=x[:n]+mv(W[first],x[:n])
            e=z-y[:n]
            g=np.zeros_like(W)
            if n>K:
                e[K:]+=mv(W[second],z[K:])
                np.add.at(g,second,e[K:,:,None]*z[K:,None,:])
                e[K:]+=mv(W[second].transpose(0,2,1),e[K:])
            np.add.at(g,first,e[:,:,None]*x[:n,None,:])
            t+=1
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            W-=LR*np.sqrt(1-.999**t)/(1-.9**t)*m/(np.sqrt(v)+1e-8)
    def act(ids,X):return X+mv(W[ids],X)
    pred=act(first,x)
    pred[K:]=act(second,pred[K:])
    i,j=held[:,0,None],held[:,1,None]
    rmse=lambda e:np.sqrt(np.mean(np.sum(e*e,axis=-1)))
    err=act(j,act(i,T))-mv(rot[j],mv(rot[i],T))
    all_ids=np.arange(K)[:,None]
    return dict(seed=seed,train_rmse=rmse(pred-y),single_rmse=rmse(act(all_ids,T)-mv(rot[all_ids],T)),
                test_rmse=rmse(err),hit=(np.linalg.norm(err,axis=-1)<=.2).mean())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--out',type=Path,default=Path('rerun'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        write_csv(args.out/'linear.csv',pool.map(run,range(50)))
