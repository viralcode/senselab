import numpy as np
from scipy.ndimage import label,find_objects
def crop(g,mask):
    idx=np.where(mask)
    if not len(idx[0]):return g
    return g[tuple(slice(x.min(),x.max()+1) for x in idx)]
def steps(g):
    yield 'input',g
    yield 'crop',crop(g,g!=0)
    bg=np.bincount(g.ravel()).argmax()
    yield 'foreground',crop(g,g!=bg)
    for i in range(10):
        if i in g:yield 'color'+str(i),crop(g,g==i)
    for link in (4,8):
        ids,count=label(g!=bg,np.ones((3,3)) if link==8 else None)
        if count:
            sizes=np.bincount(ids.ravel())[1:]
            boxes=find_objects(ids)
            yield 'largest'+str(link),g[boxes[sizes.argmax()]]
            yield 'smallest'+str(link),g[boxes[sizes.argmin()]]
    yield 'compress',g[np.r_[True,(g[1:]!=g[:-1]).any(1)]][:,np.r_[True,(g[:,1:]!=g[:,:-1]).any(0)]]
    for axis in (0,1):
        d=g.shape[axis];half=d//2
        if d>1:
            a,b=np.take(g,np.arange(half),axis),np.take(g,np.arange(d-half,d),axis)
            yield 'first'+str(axis),a
            yield 'last'+str(axis),b
            for op in [np.logical_or,np.logical_and,np.logical_xor]:
                yield op.__name__+str(axis),op(a,b).astype(int)
            yield 'mirror'+str(axis),np.concatenate([g,np.flip(g,axis)],axis)
            for off in (-1,1):yield f'shift{axis},{off}',np.roll(g,off,axis)
    yield 'majority',np.array([[bg]])
    for k in (2,3,4):
        if k*max(g.shape)<=30:
            yield f'tile{k}',np.tile(g,(k,k))
            yield f'zoom{k}',g.repeat(k,axis=0).repeat(k,axis=1)
def variants(g):
    for op,a in steps(g):
        for i,h in enumerate([a,a[::-1],a[:,::-1],a[::-1,::-1],a.T,a.T[::-1],a.T[:,::-1],a.T[::-1,::-1]]):
            yield op+'/'+str(i),h
def rule(train,queries):
    cand=[dict(variants(np.array(x['input']))) for x in train]
    expected=[np.array(x['output']) for x in train]
    options=[]
    for op in cand[0]:
        if not all(op in d and d[op].shape==t.shape for d,t in zip(cand,expected)):continue
        codes=np.concatenate([(d[op]*10+t).ravel() for d,t in zip(cand,expected)])
        u=np.unique(codes)
        if len(set(u//10))!=len(u):continue
        lut=np.arange(10);lut[u//10]=u%10
        options.append((np.sum(lut!=np.arange(10)),op,lut))
    for _,op,lut in sorted(options,key=lambda x:x[0]):
        values=[dict(variants(np.array(q))).get(op) for q in queries]
        if all(v is not None for v in values):return op,[lut[v].tolist() for v in values]
    return None,None
