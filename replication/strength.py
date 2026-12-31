"""Train with a mixture of collective and individual final-stage supervision."""
import numpy as np
import argparse, multiprocessing as mp
from pathlib import Path
import mutual as m, nonlinear as nl
from experiment import K, N, STEPS, LR
WEIGHTS=(0.,.001,.01,.03,.1,.3,1.)
BETAS=(0.,.1,1.)
def supervised(p,data,net,n,beta):
    # Mean of the individual endpoint losses equals the ensemble loss plus
    # a within-group variance. This evaluates the mixture directly.
    x,y,_=data
    first, second, mask=net
    mid,ca=m.forward(p,x[:n],first,mask)
    G=[np.zeros_like(t) for t in p]
    loss=0.
    def final(cache,avg,target):
        nonlocal loss
        (r,s,_,idx),u,h,delta,mean,alpha=cache
        e=avg-target
        dev=delta-mean[r]
        loss+=.5*((e**2).sum()+beta*np.sum(alpha[:,None]*dev**2))
        d=alpha[:,None]*(e[r]+beta*dev)
        dh=m.mv(p[1][s],d)*(1-h*h)*mask[idx]
        np.add.at(G[1],s,h[:,:,None]*d[:,None,:])
        np.add.at(G[0],idx,dh[:,:,None]*u[r,None,:])
        dx=e.copy()
        np.add.at(dx,r,np.einsum('bhd,bh->bd',p[0][idx],dh))
        return dx
    # For singleton records the first group produces final answers.
    count=min(K,n)
    (r,s,t,idx),u,h,delta,mean,alpha=ca
    use=r<count
    c=((r[use],s[use],t[use],idx[use]),u[:count],h[use],delta[use],mean[:count],alpha[use])
    final(c,mid[:count],y[:count])
    if n>K:
        end,cb=m.forward(p,mid[K:],second,mask)
        err=np.zeros_like(mid)
        err[K:]=final(cb,end,y[K:n])
        m.reverse(p,G,ca,err,'equal',mask)
    return loss,G
def train(seed,beta):
    m.world=nl.make if seed>=150 else nl.original_world
    if beta==0:return m.fit(seed,'equal')
    data,tests,cmd,p=m.init(seed)
    M=[np.zeros_like(t) for t in p]
    V=[np.zeros_like(t) for t in p]
    for n in range(1,N+1):
        net=m.graph(cmd,n,'equal')
        for step in range(STEPS):
            _,g=supervised(p,data,net,n,beta)
            t=(n-1)*STEPS+step+1
            rate=LR*np.sqrt(1-.999**t)/(1-.9**t)
            for par,mean,var,grad in zip(p,M,V,g):
                mean*=.9
                mean+=.1*grad
                var*=.999
                var+=.001*grad**2
                par-=rate*mean/(np.sqrt(var)+1e-8)
    return p,data,tests,cmd,net
def run(args):
    seed,beta=args
    p,data,(rot,held,T),cmd,net=train(seed,beta)
    rows=[]
    x=T[0]
    for k,(a,b) in enumerate(held):
        pair=(a,b)
        target=nl.act(rot[b],nl.act(rot[a],x))
        active=np.zeros(N,bool)
        active[m.OWNER[np.isin(cmd,pair)]]=True
        for weight in WEIGHTS:
            q=[t.copy() for t in p]
            for _ in range(m.ADAPT_STEPS):
                _,g=m.objective(q,data,net,N,mode='equal',selected=active)
                _,_,aux=m.agreement(q,cmd,pair,x)
                for i,use in enumerate([active,active[m.OWNER]]):
                    q[i][use]-=m.ADAPT_LR*(g[i][use]+weight*aux[i][use]+m.ANCHOR*(q[i][use]-p[i][use]))
            z,ca=m.proposals(q,cmd,a,x)
            end,cb=m.proposals(q,cmd,b,z)
            err=np.linalg.norm(end-target)
            mem=np.sqrt(2*m.objective(q,data,net,N,'equal')[0]/N)
            member=np.mean(((end+cb[-1]-target)**2).sum(1))
            rows.append(dict(seed=seed,pair=k,beta=beta,weight=weight,error=err,member=member,memory=mem,
                              spread=np.sqrt(sum(np.sum(c[-1]**2) for c in [ca,cb])/18)))
    return rows
def check():
    p,data,_,cmd,net=train(100,0)
    rng=np.random.default_rng(3)
    for n in [4,14,30]:
        net=m.graph(cmd,n,'equal')
        for beta in BETAS:
            l,g=supervised(p,data,net,n,beta)
            if beta==0:
                a,b=m.objective(p,data,net,n,'equal')
                assert np.isclose(a,l) and all(np.allclose(i,j) for i,j in zip(b,g))
            for _ in range(5):
                v=[rng.normal(size=t.shape)*.02 for t in p[:2]]+[np.zeros_like(p[2])]
                def f(d):return supervised([t+d*u for t,u in zip(p,v)],data,net,n,beta)[0]
                num=(f(1e-5)-f(-1e-5))/2e-5
                assert abs(num-sum((a*b).sum() for a,b in zip(v,g)))<1e-7
    print('Supervision derivatives passed',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--out',type=Path,default=Path('rerun'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    check()
    with mp.Pool(args.jobs) as pool:
        out=pool.map(run,[(i,b) for i in range(100,200) for b in BETAS],chunksize=1)
    m.write_csv(args.out/'strength.csv',[r for block in out for r in block])
