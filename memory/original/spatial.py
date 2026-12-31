"""Learn compact spatial keys from the demonstration cells, before neural training."""
import numpy as np
from scipy import ndimage as nd

def channels(g):
    n,m=g.shape
    u,v=np.indices(g.shape)
    hist=np.bincount(g.ravel(),minlength=10)
    bg=hist.argmax()
    fg=g!=bg
    cols={}
    def record(k,x):cols[k]=np.broadcast_to(x,g.shape)
    record('color',g)
    record('foreground',fg)
    for k,a in [('horizontal_flip',g[:,::-1]),('vertical_flip',g[::-1]),('turn',g[::-1,::-1])]:
        record(k,a)
        record(k+'_diff',a!=g)
    if n==m:
        for k,a in [('transpose',g.T),('antidiagonal',g.T[::-1,::-1]),('rotate',g[::-1].T),('rotate_back',g.T[::-1])]:
            record(k,a);record(k+'_diff',g!=a)
    record('frequency',hist[g]);record('singleton',hist[g]==1)
    record('frequency_rank',np.sum((hist>hist[g,None])&(hist>0),2))
    record('boundary',np.minimum(np.minimum(u,n-1-u),np.minimum(v,m-1-v))==0)
    for k,r,d in [('row',u,n),('col',v,m)]:
        dist=np.minimum(r,d-1-r)
        record(k+'_edge',dist==0);record(k+'_depth',dist)
        record(k+'_half',np.sign(2*r-d+1)+1)
        record(k+'_mid',2*r==d-1)
        record(k+'_odd',r%2)
    for k,r in [('sum',u+v),('diff',u-v)]:
        for z in [2,3,4,5,6]:record(k+str(z),r%z)
    dirs=[(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]
    rays=[];near=[]
    for num,(di,dj) in enumerate(dirs):
        y=nd.shift(g,(-di,-dj),order=0,cval=10)
        near.append(y)
        record('adj'+str(num),y)
        record('same'+str(num),g==y)
        record('occupied'+str(num),(y!=bg)&(y!=10))
        # Scan once in reverse order for each ray. Outside color is 10.
        a=np.full((n+2,m+2),10,dtype=np.int16)
        b=np.zeros_like(a)
        if di:
            for i in (range(n,0,-1) if di>0 else range(1,n+1)):
                ix=(i+di,slice(1+dj,m+1+dj));j=(i,slice(1,m+1))
                b[j]=a[ix];a[j]=np.where(fg[i-1],g[i-1],b[j])
        else:
            for i in (range(m,0,-1) if dj>0 else range(1,m+1)):
                b[1:-1,i]=a[1:-1,i+dj];a[1:-1,i]=np.where(fg[:,i-1],g[:,i-1],b[1:-1,i])
        b=b[1:-1,1:-1];rays.append(b)
        record('ray'+str(num),b);record('sees'+str(num),b<10)
        if num%2:
            x=rays[num-1]
            record('line'+str(num),np.minimum(x,b))
            record('between'+str(num),(x<10)&(b<10))
            record('bridge'+str(num),np.where((x==b)&(x<10),b,10))
    for lab,values in [('ray',rays),('near',near)]:
        for k,ids in [('cross',range(4)),('all',range(8)),('diagonal',range(4,8))]:
            x=np.stack([values[i] for i in ids])
            occupied=(x<10)&(x!=bg)
            record(lab+k+'count',occupied.sum(0));record(lab+k+'any',occupied.any(0))
            record(lab+k+'min',np.where(occupied,x,10).min(0))
            record(lab+k+'max',np.where(occupied,x,-1).max(0)+1)
            record(lab+k+'match',(x==g).sum(0))
            for c in range(10):record(lab+k+'has'+str(c),(x==c).any(0))
    for axis,k in [(0,'vertical'),(1,'horizontal')]:
        count=fg.sum(axis=axis,keepdims=True)
        record(k+'num',count);record(k+'full',count>0)
        record(k+'min',np.where(fg,g,10).min(axis=axis,keepdims=True))
        for c in range(10):
            q=(g==c).sum(axis=axis,keepdims=True)
            record(k+'has'+str(c),q>0)
            record(k+'count'+str(c),q)
    for kind,mask in [('ink',fg),('empty',~fg),('one',None)]:
        for link in (1,2):
            structure=nd.generate_binary_structure(2,link)
            out=np.zeros((12,n,m),np.int32)
            for mask1 in ([mask] if mask is not None else [g==i for i in np.unique(g)]):
                labs,num=nd.label(mask1,structure)
                sizes=np.bincount(labs.ravel())
                for i,(rs,cs) in enumerate(nd.find_objects(labs),1):
                    sel=labs[rs,cs]==i;h=rs.stop-rs.start;w=cs.stop-cs.start;area=sizes[i]
                    out[:,rs,cs][:,sel]=np.array([area,h,w,area==h*w,h==w,area==1,area==sizes[1:].max(),area==sizes[1:].min(),rs.start==0 or cs.start==0 or rs.stop==n or cs.stop==m,h>w,area%2,min(h,w)==1])[:,None]
            for tag,a in zip(('size','height','width','solid','square','single','largest','smallest','border','tall','odd','thin'),out):
                record(kind+str(link)+'_'+tag,a)
    return cols

def align(g,h,w):
    x,y=np.indices((h,w))
    a,b=g.shape
    i=(x*a+a//2)//h;j=(y*b+b//2)//w
    d={k:v[i,j].ravel() for k,v in channels(g).items()}
    for k,p,q in [('tile',x%a,y%b),('fliptile',x%a,b-1-y%b),('nearest_top',x*a//h,y*b//w),
                  ('transpose_tile',y%a,x%b),('corner',np.minimum(x,a-1),np.minimum(y,b-1))]:
        d[k]=g[p,q].ravel()
    return d

def dim(a,b,x):
    if a==b:return x
    if len(set(b))==1:return b[0]
    for k in range(1,8):
        for c in [0,-1,1,-2,2]:
            if all(u*k+c==v for u,v in zip(a,b)):return np.clip(x*k+c,1,30)
            if all((u+c)//k==v for u,v in zip(a,b)):return np.clip((x+c)//k,1,30)
    return x
def order(train,queries):
    a=[np.shape(t['input']) for t in train];b=[np.shape(t['output']) for t in train]
    return [[int(dim([s[i] for s in a],[s[i] for s in b],np.shape(g)[i])) for i in range(2)] for g in queries]

def growdata(train,queries):
    dims=order(train,queries)
    rows=[align(np.array(t['input']),*np.shape(t['output'])) for t in train]+[align(np.array(g),*d) for g,d in zip(queries,dims)]
    names=[k for k in rows[0] if all(k in r for r in rows)]
    X=np.vstack([np.array([r[k] for k in names],dtype=np.int32).T for r in rows])
    y=np.concatenate([np.ravel(t['output']) for t in train])
    n=len(y);N=len(X)
    # Greedy conditional information gain. Penalize predicates fragmenting examples.
    def entropy(counts):
        v=counts[counts>0]
        return (v*np.log(v)).sum()
    groups=np.zeros(n,dtype=np.int64)
    chosen=[]
    H=entropy(np.array([n]))-entropy(np.bincount(y))
    best_values=[]
    for step in range(7):
        if H<1e-5:break
        best=(0,None)
        for j in range(len(names)):
            if j in chosen:continue
            x=X[:n,j]
            if x.min()==x.max():continue
            pair=groups*(int(x.max())+1)+x
            if pair.max()>4000:pair=np.unique(pair,return_inverse=True)[1]
            tot=np.bincount(pair)
            h=entropy(tot)-entropy(np.bincount(10*pair+y))
            add=np.count_nonzero(tot)-groups.max()-1
            improvement=(H-h)/(1+0.045*add)
            if improvement>best[0]+1e-6:best=(improvement,j,pair,h)
        if best[1] is None:break
        _,j,pair,H=best;chosen.append(j)
        groups=np.unique(pair,return_inverse=True)[1]
        if groups.max()>=70:break
    if not chosen:chosen=[0]
    keys,inv=np.unique(X[:,chosen],axis=0,return_inverse=True)
    hist=np.bincount(10*inv[:n]+y,minlength=len(keys)*10).reshape(-1,10)
    ids=np.flatnonzero(hist.sum(1)>0)
    ids=ids[np.argsort(-hist.sum(1)[ids],kind='stable')[:96]]
    # Build a compact categorical embedding using levels observed on support.
    codes=[]
    for col in keys.T:
        available=np.unique(col[ids])
        codes.append((col[:,None]==available).astype(float))
    z=np.concatenate(codes,1);z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1)
    return dict(dims=dims,features=[names[j] for j in chosen],keys=z.tolist(),train=ids.tolist(),labels=hist[ids].argmax(1).tolist(),counts=hist[ids].tolist(),query=inv[n:].tolist(),support=inv[:n].tolist(),target=y.tolist())
