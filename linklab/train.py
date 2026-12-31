"""One small MLP per training example. Frozen input-only neighbor retrieval."""
import numpy as np, sys, time, csv
from dataio import root
EPOCHS=36
def soft(z):
    e=np.exp(z-z.max(axis=1,keepdims=True))
    return e/e.sum(1,keepdims=True)
def forward(p,x,idx,h):
    w=p[idx,:h,:48]
    v=p[idx,:h,48:]
    a=np.tanh(np.einsum('bkhf,bf->bkh',w,x))
    z=np.einsum('bkh,bkho->bko',a,v)
    return z,a,v
def predict(p,x,idx,h=4):
    return np.vstack([forward(p,x[i:i+512],idx[i:i+512],h)[0].mean(1) for i in range(0,len(x),512)])
def step(p,M,V,g,t,lr):
    M*=.9
    M+=.1*g
    V*=.999
    V+=.001*g*g
    p-=lr*np.sqrt(1-.999**t)/(1-.9**t)*M/(np.sqrt(V)+1e-8)
def gradient(p,X,y,idx,h,order,starts):
    # The backward pass sums each example's contribution into its neighbors.
    g=np.empty((idx.size,h,58),dtype='f')
    for i in range(0,len(y),512):
        sl=slice(i,i+512)
        x=X[sl]
        z,a,v=forward(p,x,idx[sl],h)
        d=soft(z.mean(1))
        d[np.arange(len(x)),y[sl]]-=1.
        d/=idx.shape[1]
        dh=np.einsum('bo,bkho->bkh',d,v)*(1-a*a)
        dest=g[i*idx.shape[1]:(i+len(x))*idx.shape[1]].reshape(len(x),idx.shape[1],h,58)
        dest[:,:,:,:48]=dh[:,:,:,None]*x[:,None,None,:]
        dest[:,:,:,48:]=a[:,:,:,None]*d[:,None,None,:]
    # Ordered by owner. For every member all incoming gradients are summed.
    if idx.shape[1]==1:return g
    out=np.empty_like(p[:,:h])
    for lo in range(0,len(X),1024):
        hi=min(lo+1024,len(X))
        a,b=starts[lo],starts[hi]
        out[lo:hi]=np.add.reduceat(g[order[a:b]],starts[lo:hi]-a,axis=0)
    return out
def run(task,mode,seed):
    start=time.monotonic()
    file=root/'data'/(task+'_ready.npz')
    with np.load(file) as d:X,y,T,u,ids,test=[d[k] for k in ('X','y','T','u','ids','test')]
    if mode=='own':ids=np.arange(len(X),dtype='i')[:,None]
    order=np.argsort(ids.ravel(),kind='stable')
    starts=np.r_[0,np.cumsum(np.bincount(ids.ravel()))]
    assert np.all(np.diff(starts)>0)
    p=np.zeros((len(X),4,58),dtype='f')
    p[:,:,:48]=np.random.default_rng(seed).normal(size=(len(X),4,48))
    M=np.zeros_like(p)
    V=np.zeros_like(p)
    rows=[]
    for epoch in range(1,EPOCHS+1):
        h=2 if epoch<=6 else 4
        g=gradient(p,X,y,ids,h,order,starts)
        step(p[:,:h],M[:,:h],V[:,:h],g,epoch,.04)
        if epoch in (1,6,12,24,36):
            z=predict(p,T,test,h)
            acc=(z.argmax(1)==u).mean()
            ce=-np.log(soft(z)[np.arange(len(T)),u]).mean()
            print(task,seed,mode,epoch,acc,ce,round(time.monotonic()-start,2),flush=True)
            rows.append([task,seed,mode,epoch,h,acc,ce])
    prefix=task+'_'+mode+str(seed)
    (root/'results').mkdir(exist_ok=True)
    with open(root/'results'/(prefix+'.csv'),'w') as f:
        w=csv.writer(f)
        w.writerow(['task','seed','mode','epoch','width','accuracy','cross_entropy'])
        w.writerows(rows)
    np.save(root/'results'/(prefix+'.npy'),z)
    if seed==11:
        with np.load(file) as d:
            np.savez(root/'results'/(prefix+'.npz'),p=p,X=X,mean=d['mean'],components=d['components'])
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
