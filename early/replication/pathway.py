"""A fresh test isolating the state derivative of the second disagreement term."""
import numpy as np
from mutual import (mp, Path, argparse, fit, proposals, predict, mv, N, D, OWNER,
                    objective, write_csv, ADAPT_STEPS, ADAPT_LR, ANCHOR, agreement)

def state_gradient(p,cmd,pair,x):
    mid,a=proposals(p,cmd,pair[0],x)
    _,b=proposals(p,cmd,pair[1],mid)
    slots,nets,mask,_,h,diff=b
    dh=mv(p[1][slots],diff)*(1-h*h)*mask
    dz=np.einsum('nhd,nh->d',p[0][nets],dh)
    return mid,dz,a

def intervene(p,cmd,pair,x,detach):
    _,_,grad=agreement(p,cmd,pair,x)
    if detach:
        _,dz,(slots,nets,mask,start,h,_)=state_gradient(p,cmd,pair,x)
        d=np.broadcast_to(dz/len(slots),(len(slots),D))
        dh=mv(p[1][slots],d)*(1-h*h)*mask
        np.add.at(grad[1],slots,-h[:,:,None]*d[:,None,:])
        np.add.at(grad[0],nets,-dh[:,:,None]*start[None,None,:])
    return grad

def one(seed):
    p,data,(R,held,T),cmd,net=fit(seed,'equal')
    rows=[]
    for k,pair in enumerate(held):
        active=np.zeros(N,dtype=bool)
        active[OWNER[np.isin(cmd,pair)]]=True
        for t,x in enumerate(T[:4]):
            z,dz,_=state_gradient(p,cmd,pair,x)
            for mode,lam in [('frozen',0),('replay',0),('full',.01),('full',.1),
                             ('stop',.1),('full',1.),('stop',1.)]:
                q=[v.copy() for v in p]
                for _ in range(ADAPT_STEPS if mode!='frozen' else 0):
                    _,g=objective(q,data,net,N,mode='equal',selected=active)
                    if lam:
                        aux=intervene(q,cmd,pair,x,mode=='stop')
                        for a,b in zip(g,aux):a+=lam*b
                    for i,use in enumerate([active,active[OWNER]]):
                        q[i][use]-=ADAPT_LR*(g[i][use]+ANCHOR*(q[i][use]-p[i][use]))
                y,spread=predict(q,cmd,pair,x)
                m,_=proposals(q,cmd,pair[0],x)
                target=mv(R[pair[1]],mv(R[pair[0]],x))
                rows.append(dict(seed=seed,pair=k,query=t,mode=mode,weight=lam,radial=z@dz,
                                 mid=np.linalg.norm(m),radius=np.linalg.norm(y),
                                 spread=np.sqrt(spread),error=np.linalg.norm(y-target)))
    return rows

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--jobs',type=int,default=1)
    arg.add_argument('--out',type=Path,default=Path('rerun'))
    args=arg.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        write_csv(args.out/'pathway.csv',[r for rows in pool.map(one,range(100,150),chunksize=1) for r in rows])
