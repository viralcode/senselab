"""Six untied command maps with exactly 1836 trainable parameters."""
import numpy as np
from mutual import K,D,N,STEPS,LR,mp,argparse,Path,write_csv,predict
from nonlinear import act
from factorial import model

def wide(seed,data,scale):
    x,y,pairs=data
    W=np.random.default_rng(seed+5000).normal(0,.28,(6,51,3))
    V=np.zeros_like(W)
    assert W.size+V.size==1836
    m=np.zeros((2,*W.shape))
    v=m.copy()
    t=0
    def step(i,u):
        h=np.tanh(np.einsum('...hd,...d->...h',W[i],u))
        return u+scale*np.einsum('...hd,...h->...d',V[i],h),(i,u,h)
    def back(cache,d,G):
        i,u,h=cache
        dz=scale*np.einsum('nhd,nd->nh',V[i],d)*(1-h*h)
        np.add.at(G[0],i,dz[:,:,None]*u[:,None,:])
        np.add.at(G[1],i,scale*h[:,:,None]*d[:,None,:])
        return d+np.einsum('nhd,nh->nd',W[i],dz)
    for n in range(1,N+1):
        f=np.r_[np.arange(min(K,n)),pairs[:max(n-K,0),0]]
        b=pairs[:max(n-K,0),1]
        for _ in range(STEPS):
            z,ca=step(f,x[:n])
            e=z-y[:n]
            g=np.zeros_like(m)
            if n>K:
                out,cb=step(b,z[K:])
                e[K:]=back(cb,out-y[K:n],g)
            back(ca,e,g)
            t+=1
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            updates=LR*np.sqrt(1-.999**t)/(1-.9**t)*m/(np.sqrt(v)+1e-8)
            W-=updates[0]
            V-=updates[1]
    return lambda i,u:step(i,u)[0]

def run(seed):
    p,data,(rot,held,T),cmd,net=model(seed)
    rows=[]
    for label,scale in [('pool',None),('wide',1),('scaled',1/9)]:
        if scale:step=wide(seed,data,scale)
        errors=[]
        for pair in held:
            a,b=pair
            y=step(b,step(a,T)) if scale else predict(p,cmd,pair,T)[0]
            errors.extend(np.sum((y-act(rot[b],act(rot[a],T)))**2,axis=1))
        rows.append(dict(seed=seed,method=label,rmse=np.sqrt(np.mean(errors))))
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=4)
    a.add_argument('--out',type=Path,default=Path('rerun'))
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        write_csv(args.out/'capacity.csv',[r for block in pool.map(run,[*range(50),*range(150,200)],chunksize=1) for r in block])
