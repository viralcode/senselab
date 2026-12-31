"""Intervene on four agreement-gradient paths. Replays are identical in specification."""
import argparse, multiprocessing as mp
from pathlib import Path
import numpy as np
from mutual import (N,OWNER,mv,objective,proposals,fit,ADAPT_LR,ANCHOR,
                    ADAPT_STEPS,write_csv,agreement,predict)
import mutual, nonlinear
def grad(p,cmd,pair,x,mask):
    # 1 A, 2 B, 4 H, 8 S
    mid,a=proposals(p,cmd,pair[0],x)
    end,b=proposals(p,cmd,pair[1],mid)
    gw=np.zeros_like(p[0])
    gv=np.zeros_like(p[1])
    for stage,c in [(2,b),(1,a)]:
        slots,nets,live,u,h,r=c
        dh=mv(p[1][slots],r)*(1-h*h)*live
        if mask&4:
            gw[nets]+=dh[:,:,None]*u
        if mask&stage:
            gv[slots]+=h[:,:,None]*r[:,None,:]
        if stage==2 and mask&8:
            dz=np.einsum('nhd,nh->d',p[0][nets],dh)
            s,i,l,inp,ha,_=a
            d=np.broadcast_to(dz/len(i),(len(i),3))
            gw[i]+=(mv(p[1][s],d)*(1-ha*ha)*l)[:,:,None]*inp
            gv[s]+=ha[:,:,None]*d[:,None,:]
    return gw,gv
def preserve(q,cmd,pair,x,rho):
    p=[v.copy() for v in q]
    u=x
    for c in pair:
        u,(s,i,live,inp,h,r)=proposals(p,cmd,c,u)
        den=np.sum(h*h,axis=1)
        assert np.min(den)>1e-14
        p[1][s]+=(rho-1)*h[:,:,None]*r[:,None,:]/den[:,None,None]
    return p
def model(seed):
    if seed>=150:
        mutual.world=nonlinear.make
    else:
        mutual.world=nonlinear.original_world
    return fit(seed,'equal')
def one(args):
    seed,nq=args
    p,data,(rot,held,T),cmd,net=model(seed)
    rows=[]
    for k,pair in enumerate(held):
        active=np.zeros(N,dtype=bool)
        active[OWNER[np.isin(cmd,pair)]]=True
        for j,x in enumerate(T[:nq]):
            def record(code,q):
                end,spread=predict(q,cmd,pair,x)
                mid=proposals(q,cmd,pair[0],x)[0]
                target=nonlinear.act(rot[pair[1]],nonlinear.act(rot[pair[0]],x))
                rows.append(dict(seed=seed,pair=k,query=j,code=code,error=np.linalg.norm(end-target),
                     mid=np.linalg.norm(mid),spread=np.sqrt(spread),
                     memory=np.sqrt(2*objective(q,data,net,N,'equal')[0]/N)))
                return end,np.sqrt(spread)
            record(-1,p)
            for code in range(16):
                q=[v.copy() for v in p]
                for s in range(ADAPT_STEPS):
                    _,g=objective(q,data,net,N,mode='equal',selected=active)
                    if code:
                        w,v=grad(q,cmd,pair,x,code)
                        g[0]+=w
                        g[1]+=v
                    for a,use in enumerate([active,active[OWNER]]):
                        q[a][use]-=ADAPT_LR*(g[a][use]+ANCHOR*(q[a][use]-p[a][use]))
                y,sd=record(code,q)
                if code==0:
                    replay=q
                    y0,sd0=y,sd
            control=preserve(replay,cmd,pair,x,sd/sd0)
            yc,sdc=record(16,control)
            assert np.max(abs(yc-y0))<1e-10 and abs(sd-sdc)<1e-10
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=4)
    a.add_argument('--out',type=Path,default=Path('rerun'))
    a.add_argument('--count',type=int,default=50)
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        for s,name in [(100,'rot'),(150,'twist')]:
            rows=pool.map(one,[(i,4 if s==100 else 1) for i in range(s,s+args.count)],chunksize=1)
            write_csv(args.out/(name+'.csv'),[r for world in rows for r in world])
            print(name,'done',flush=True)
