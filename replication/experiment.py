"""Growing experience networks. Python 3.10+ and NumPy. No downloads."""
import argparse, csv, math, time
from pathlib import Path
import numpy as np

D, K, N, H, AGE = 3, 6, 30, 8, 5
STEPS, LR, CORRECTION = 25, .012, .15
MODES = ['full','stop','fixed_links','small','wide','shared']

def unit(rng,shape):
    x=rng.normal(size=(*shape,D))
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def world(seed):
    rng=np.random.default_rng(seed)
    # Six unknown rotations. Only the simulator and scorer can access these.
    axes=unit(rng,(K,))
    angle=rng.uniform(.45,1.35,K)
    R=[]
    for (a,b,c),theta in zip(axes,angle):
        skew=np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
        R.append(np.eye(3)+np.sin(theta)*skew+(1-np.cos(theta))*(skew@skew))
    R=np.array(R)
    # Hold out one outgoing and incoming directed edge per command.
    perm=rng.permutation(K)
    withheld=list(zip(perm,np.roll(perm,-1)))
    observed=[(i,j) for i in range(K) for j in range(K) if i!=j and (i,j) not in withheld]
    rng.shuffle(observed)
    pairs=np.array(observed)
    x=unit(rng,(N,))
    y=np.vstack([mv(R,x[:K]),mv(R[pairs[:,1]],mv(R[pairs[:,0]],x[K:]))])
    test=unit(rng,(128,))
    # Initialize each private MLP independently. Zero final weights allow
    # insertion of new neurons without changing previous predictions.
    W=rng.normal(0,.28,(N,H,D))
    V=np.zeros((N,H,D))
    links=np.ones((N-K,2))
    return (x,y,pairs),(R,np.array(withheld),test),[W,V,links]

def mv(A,x):
    return np.einsum('...ij,...j->...i',A,x)

def fwd(p,ids,x,width):
    W,V,_=p
    h=np.tanh(mv(W[ids],x))
    h*=np.arange(H)<width[ids,None]
    return np.einsum('...hi,...h->...i',V[ids],h),(ids,x,h)

def back(p,g,cache,dout):
    ids,x,h=cache
    W,V,_=p
    dh=mv(V[ids],dout)*(1-h*h)
    # Inactive hidden units have zero output weights and zero activation.
    np.add.at(g[1],ids,h[:,:,None]*dout[:,None,:])
    np.add.at(g[0],ids,dh[:,:,None]*x[:,None,:])
    return np.einsum('bhi,bh->bi',W[ids],dh)

def widths(n,mode):
    age=n-np.arange(N)
    size=np.where(age>AGE,H,H//2)
    if mode=='wide':size[:]=H
    if mode=='small':size[:]=H//2
    if mode=='shared':size[K:]=0
    return np.where(age>0,size,0)

def loss_grad(p,data,n,mode,only=None):
    """Manual reverse-mode differentiation across the graph and inside each MLP."""
    x,y,pairs=data
    w=widths(n,mode)
    g=[np.zeros_like(v) for v in p]
    k=min(K,n)
    delta,base=fwd(p,np.arange(k),x[:k],w)
    e=x[:k]+delta-y[:k]
    if only is not None:e[:]=0
    loss=.5*np.sum(e**2)
    back(p,g,base,e)
    if n<=K:return loss,g
    m=n-K
    i,j=pairs[:m].T
    a,b=p[2][:m].T
    start=x[K:n]
    first,c1=fwd(p,i,start,w)
    mid=start+a[:,None]*first
    second,c2=fwd(p,j,mid,w)
    end=mid+b[:,None]*second
    local,c3=fwd(p,np.arange(K,n),end,w)
    err=end+CORRECTION*local-y[K:n]
    if only is not None:err[np.arange(m)!=only]=0
    loss+=.5*np.sum(err**2)
    # Even in stop mode train the new net and its two link weights.
    de=err+back(p,g,c3,CORRECTION*err)
    g[2][:m,1]=np.sum(de*second,axis=1)
    # Differentiate through B's input for the first gate, even if B's weights
    # are detached. stop removes parameter updates from other experiences only.
    dest=g if mode!='stop' else [np.zeros_like(v) for v in p]
    dm=de+back(p,dest,c2,b[:,None]*de)
    g[2][:m,0]=np.sum(dm*first,axis=1)
    back(p,dest,c1,a[:,None]*dm)
    if mode in ('fixed_links','shared'):g[2].fill(0)
    return loss,g

def evaluate(p,data,tests,n,mode):
    # A novel combination has no private correction or fitted gates.
    # Compose just the two learned command nets with unit links.
    R,held,T=tests
    x,y,pairs=data
    w=widths(n,mode)
    def run(ids,X):
        return X+fwd(p,ids,X,w)[0]
    def metrics(prefix,diff):
        d=np.linalg.norm(diff,axis=-1)
        return {prefix+'_rmse':float(np.sqrt(np.mean(d**2))),
                prefix+'_hit':float(np.mean(d<=.20))}
    out={}
    ids=np.arange(K)[:,None]
    out.update(metrics('single',run(ids,T)-mv(R[ids],T)))
    i,j=held.T
    i,j=i[:,None],j[:,None]
    pred=run(j,run(i,T))
    out.update(metrics('unseen',pred-mv(R[j],mv(R[i],T))))
    out.update(metrics('recall',run(np.arange(K),x[:K])-y[:K]))
    loss,_=loss_grad(p,data,n,mode)
    out['training_rmse']=float(np.sqrt(2*loss/n))
    out['parameters']=int(2*D*sum(w)+(0 if mode in ('fixed_links','shared') else 2*(n-K)))
    return out

def train(seed,mode,steps=STEPS):
    data,tests,p=world(seed)
    mom=[np.zeros_like(v) for v in p]
    var=[np.zeros_like(v) for v in p]
    rows=[]
    for n in range(1,N+1):
        # Budget matched across modes. Replay all observed experiences only.
        for s in range(steps):
            loss,grads=loss_grad(p,data,n,mode)
            t=(n-1)*steps+s+1
            rate=LR*math.sqrt(1-.999**t)/(1-.9**t)
            for q,m,v,g in zip(p,mom,var,grads):
                m*=.9
                m+=.1*g
                v*=.999
                v+=.001*g*g
                q-=rate*m/(np.sqrt(v)+1e-8)
        if n in (6,12,18,24,30):
            rows.append(dict(seed=seed,mode=mode,n=n,**evaluate(p,data,tests,n,mode)))
    return rows,p

def per_seed(seed):
    return [row for mode in MODES for row in train(seed,mode)[0]]

def run(count,jobs,out):
    import multiprocessing as mp
    out.mkdir(parents=True,exist_ok=True)
    with mp.Pool(jobs) as pool:
        rows=[r for block in pool.map(per_seed,range(count),chunksize=1) for r in block]
    with (out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('mode, number of experiences, mean metrics')
    for m in MODES:
        for n in [6,12,18,24,30]:
            selected=[r for r in rows if r['mode']==m and r['n']==n]
            print(m,n,*[f'{k}={np.mean([r[k] for r in selected]):.5f}' for k in ('unseen_rmse','unseen_hit','single_rmse','recall_rmse','training_rmse','parameters')])
    return rows

def check():
    """Single endpoint loss. Check every active weight against central differences."""
    data,_,p=world(7)
    n=K+1
    a,b=data[2][0]
    rng=np.random.default_rng(123)
    width=widths(n,'full')
    p[1][:n]=rng.normal(0,.13,p[1][:n].shape)
    p[1][np.arange(H)>=width[:,None]]=0
    p[2][0]=[.91,1.08]
    _,g=loss_grad(p,data,n,'full',only=0)
    _,detached=loss_grad(p,data,n,'stop',only=0)
    norms=lambda grad:[float(np.hypot(np.linalg.norm(grad[0][i]),np.linalg.norm(grad[1][i]))) for i in (a,b,K)]+[float(np.linalg.norm(grad[2][0]))]
    print('Gradient norms (first command, second command, pair net, link vector)')
    print('full',norms(g),'stop',norms(detached))
    assert min(norms(g))>1e-6 and norms(detached)[:2]==[0.,0.]
    assert np.allclose(norms(g)[2:],norms(detached)[2:])
    assert np.all(g[1][np.arange(H)>=width[:,None]]==0)
    errors=[]
    for layer,param in enumerate(p):
        ids=np.argwhere(np.arange(H)<width[:,None]) if layer<2 else []
        indices=[(i,h,j) for i,h in ids for j in range(D)] if layer<2 else [(0,0),(0,1)]
        for idx in indices:
            val=param[idx]
            param[idx]=val+1e-6
            plus=loss_grad(p,data,n,'full',only=0)[0]
            param[idx]=val-1e-6
            minus=loss_grad(p,data,n,'full',only=0)[0]
            param[idx]=val
            errors.append(abs((plus-minus)/2e-6-g[layer][idx]))
    print(len(errors),'gradients checked, maximum absolute error',max(errors))
    assert max(errors)<1e-7
    assert not set(map(tuple,data[2])) & set(map(tuple,world(7)[1][1]))
    # Exact continuity when new neurons are switched on before an update.
    idx=np.arange(n)
    t=data[0][:n]
    assert np.array_equal(fwd(p,idx,t,width)[0],fwd(p,idx,t,widths(n,'wide'))[0])
    # There is no gradient path into an unrelated module from this one loss.
    assert not any(np.any(layer[[i for i in range(K) if i not in (a,b)]]) for layer in g[:2])
    print('Checks passed.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds',type=int,default=50)
    cli.add_argument('--jobs',type=int,default=1)
    cli.add_argument('--out',type=Path,default=Path('rerun'))
    cli.add_argument('--check-only',action='store_true')
    args=cli.parse_args()
    check()
    if not args.check_only:run(args.seeds,args.jobs,args.out)
