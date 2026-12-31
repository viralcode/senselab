"""Learn a per-task mapping from relational cell features to output colors.

This model has no access to task IDs or to example data outside its arguments.
Features are row-major and have the same meaning and width on every grid.
"""
import numpy as np
from scipy import ndimage as ndi
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier

_EYE = np.eye(11, dtype=np.int16)
_FULL = np.ones((3,3), bool)
_CROSS = ndi.generate_binary_structure(2,1)


def _components(g, bg, struct, separate, y, x):
    """Properties of each cell's entire component, including enclosed voids."""
    labels = np.zeros_like(g)
    n = 0
    masks = [g==k for k in np.unique(g)] if separate else [g!=bg, g==bg]
    for mask in masks:
        part, count = ndi.label(mask, structure=struct)
        labels[mask] = part[mask] + n
        n += count
    sizes = np.bincount(labels.ravel())
    lo = np.array([g.shape,]*(n+1))
    hi = np.zeros_like(lo)
    for dim, z in enumerate([y,x]):
        np.minimum.at(lo[:,dim], labels, z)
        np.maximum.at(hi[:,dim], labels, z)
    h,w = g.shape
    touch = np.minimum(lo, np.array([h-1,w-1])-hi)==0
    size = sizes[labels]
    height, width = (hi-lo+1)[labels].transpose(2,0,1)
    t,l = lo[labels].transpose(2,0,1)
    b,r = hi[labels].transpose(2,0,1)
    ny = y-t
    nx = x-l
    my = b-y
    mx = r-x
    edge = (ny==0)|(my==0)|(nx==0)|(mx==0)
    k = np.bincount((labels*10+g).ravel(), minlength=(n+1)*10).reshape(-1,10)
    border = (lo==0).sum(axis=1)+(hi==[h-1,w-1]).sum(axis=1)
    return [size, width, height, height*width-size, size/(height*width),
            width==height, width>height, width==1, height==1,
            (width==1)|(height==1), ny,nx,my,mx, edge,
            (ny==my)&(nx==mx), (ny==my)|(nx==mx),
            ((ny==0)|(my==0))&((nx==0)|(mx==0)),
            ny==nx, mx==ny, touch.any(1)[labels],border[labels],
            (k>0).sum(1)[labels], k.argmax(1)[labels],
            np.bincount(sizes[1:])[size]]


def _rays(g, bg, y, x):
    """Nearest visible foreground cell in eight directions, excluding self."""
    h,w=g.shape
    fg=(g!=bg)
    for lane,pos,length in [(y,x,w),(x,y,h),(x-y+h-1,y,h),(x+y,y,h)]:
        k=int(lane.max())+1
        vis=np.full((k,length+2),-1,int)
        val=np.full((k,length+2),10,int)
        vis[lane,pos+1]=np.where(fg,pos,-1)
        val[lane,pos+1]=g
        a=np.maximum.accumulate(vis,axis=1)[lane,pos]
        b=np.minimum.accumulate(np.where(vis<0,length,vis)[:,::-1],axis=1)[:,::-1][lane,pos+2]
        yield val[lane,a+1],val[lane,b+1],np.where(a<0,0,pos-a),np.where(b==length,0,b-pos)


def features(grid):
    """Return float32 (height * width, features) on a 0..9 grid. No fitting."""
    g=np.asarray(grid,dtype=np.int32)
    h,w=g.shape
    y,x=np.indices(g.shape)
    count=np.bincount(g.ravel(),minlength=10)
    bg=count.argmax()
    fg=g!=bg
    def one(z): return _EYE[z][:,:,:10]
    cols=[one(g),g,fg,count[g],(count[:,None]>count[None,:]).sum(0)[g],
          count[g]/g.size, g==0, g==g.max(), g==g.min()]
    pre=np.pad(g,2,constant_values=10)
    neighbors=[]
    for dy,dx in [(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(1,1),(1,-1),(-1,1)]:
        v=pre[2+dy:2+h+dy,2+dx:2+w+dx]
        neighbors.append(v)
        cols += [v,v==g,(v!=bg)&(v!=10),pre[2+2*dy:2+h+2*dy,2+2*dx:2+w+2*dx]]
    for n in (4,8):
        ch=np.stack(neighbors[:n])
        hist=_EYE[ch].sum(axis=0)[:,:,:10]
        hist[:,:,bg]=0
        cols += [hist,(ch==g).sum(0),hist.sum(2),(hist>0).sum(2),hist.argmax(2),hist.max(2)]
    for struct in [_CROSS,_FULL]:
        cols += _components(g,bg,struct,True,y,x)
    cols += _components(g,bg,_CROSS,False,y,x)
    raycols=[]
    for a,b,da,db in _rays(g,bg,y,x):
        both=(a!=10)&(b!=10)
        raycols.extend((a,b))
        cols += [a,b,da,db,da+db,abs(da-db),both,both&(a==b),
                 both&(a!=b),both&(da==db),np.where(both&(a==b),a,10),
                 np.where((da!=0)&((db==0)|(da<db)),a,b),a==g,b==g]
    vis=_EYE[np.stack(raycols)].sum(0)[:,:,:10]
    cols += [vis, vis.sum(2),vis.argmax(2),vis.max(2),(vis>0).sum(2)]
    for axis in (0,1):
        hist=one(g).sum(axis=axis,keepdims=True)
        own=np.take_along_axis(hist,g[:,:,None],axis=2)[:,:,0]
        hist[:,:,bg]=0
        cols += [hist,hist.sum(2),hist.max(2),hist.argmax(2),own,(hist>0).sum(2)]
    for r in (g[::-1],g[:,::-1],g[::-1,::-1],g.T if h==w else g):
        cols += [r,r==g,r!=bg]
    # Coordinates relative to the whole grid and to the foreground bounding box.
    if fg.any():
        fy,fx=np.where(fg)
        top,bottom,left,right=fy.min(),fy.max(),fx.min(),fx.max()
    else:top,bottom,left,right=0,h-1,0,w-1
    cols += [y,x,h-1-y,w-1-x,y/h,x/w, y-x, y+x, y==x, x+y==w-1,
             (x==0)|(x==w-1)|(y==0)|(y==h-1),y-top,x-left,bottom-y,right-x,
             (y>=top)&(y<=bottom)&(x>=left)&(x<=right)]
    for z in (x,y):
        for m in [2,3,4]:cols.append(z%m)
    def matrix(z):
        if z.ndim==2:z=z[:,:,None]
        return np.broadcast_to(z,(h,w,z.shape[-1])).reshape(h*w,-1)
    return np.concatenate([matrix(z) for z in cols],axis=1,dtype=np.float32)


def _sources(grid):
    """Candidate nonconstant output colors copied from the input grid."""
    g=np.asarray(grid,dtype=np.int32)
    h,w=g.shape
    y,x=np.indices(g.shape)
    bg=np.bincount(g.ravel()).argmax()
    # Each column is a relational reference, reused across all demonstrations.
    vals=[g[::-1],g[:,::-1],g[::-1,::-1]]
    if h==w:vals.append(g.T)
    else:vals.append(np.full_like(g,10))
    raycols=[]
    for a,b,da,db in _rays(g,bg,y,x):
        raycols.extend([a,b])
        vals.extend([a,b,np.where((a!=10)&((b==10)|(da<=db)),a,b)])
    for n in (4,8):
        vis=_EYE[np.stack(raycols[:n])].sum(0)[:,:,:10]
        vals.append(np.where(vis.max(2)>0,vis.argmax(2),10))
    for axis in (0,1):
        hist=_EYE[g][:,:,:10].sum(axis=axis,keepdims=True)
        hist[:,:,bg]=0
        vals.append(np.broadcast_to(np.where(hist.max(2)>0,hist.argmax(2),10),g.shape))
    near=ndi.distance_transform_edt(g==bg,return_distances=False,return_indices=True)
    vals.append(g[tuple(near)])
    for struct in (_CROSS,_FULL):
        labels,n=ndi.label(g!=bg,structure=struct)
        counts=np.bincount((labels*10+g).ravel(),minlength=(n+1)*10).reshape(-1,10)
        counts[0]=0
        vals.append(np.where(labels>0,counts.argmax(1)[labels],10))
    return np.column_stack([v.ravel() for v in vals])


def solve(train,queries):
    """Classify cells with direct-color and change-vs-copy encodings."""
    if not train or not len(queries) or any(np.shape(r['input'])!=np.shape(r['output']) for r in train):
        return None,None
    x = np.vstack([features(r['input']) for r in train])
    q = np.vstack([features(g) for g in queries])
    varies = np.ptp(x,axis=0)>0
    inp = np.concatenate([np.asarray(r['input']).ravel() for r in train])
    out = np.concatenate([np.asarray(r['output']).ravel() for r in train])
    src = np.concatenate([np.asarray(g).ravel() for g in queries])
    if not np.any(varies):
        return None,None
    x,q=x[:,varies],q[:,varies]
    votes=np.zeros((len(q),10),float)
    exact=[]
    for labels in [out,np.where(out==inp,10,out)]:
        # A small exact decision tree can discover a single reusable condition.
        # The randomized forest provides fallback votes on ambiguous conditions.
        dt=DecisionTreeClassifier(random_state=7).fit(x,labels)
        complete=np.array_equal(dt.predict(x),labels)
        leaves=dt.get_n_leaves()
        if complete:exact.append(leaves)
        forest=ExtraTreesClassifier(n_estimators=16,max_features=.45,random_state=7,n_jobs=1).fit(x,labels)
        for clf,weight in [(dt,(4 if leaves<=7 else 1) if complete else .25),(forest,2)]:
            proba=clf.predict_proba(q)*weight
            for i,c in enumerate(clf.classes_):
                if c==10:votes[np.arange(len(q)),src]+=proba[:,i]
                else:votes[:,c]+=proba[:,i]
    pred=votes.argmax(1)
    vote_share=np.mean(votes.max(axis=1)/votes.sum(axis=1))
    desc='relational trees with mean top vote %.3f'%vote_share
    # Prefer a smaller, exact binary decision tree when it can express the
    # action by reference to colors in the current grid. This can handle
    # examples whose target colors were absent from every demonstration.
    swap=(inp!=out)
    if len(np.unique(out[swap]))>=2:
        pool=np.vstack([_sources(r['input']) for r in train])
        valid=np.flatnonzero(np.all(pool[swap]==out[swap,None],axis=0))
        if len(valid):
            change=DecisionTreeClassifier(random_state=7).fit(x,swap)
            if np.array_equal(change.predict(x),swap) and change.get_n_leaves()<min(exact or [0]):
                cand=np.vstack([_sources(g) for g in queries])[:,valid]
                mask=change.predict(q)
                final=np.where(mask[:,None],cand,src[:,None])
                final=final[:,np.all(final<10,axis=0)]
                if final.shape[1]:
                    values,counts=np.unique(final.T,return_counts=True,axis=0)
                    pred=values[np.argmax(counts)]
                    desc='relational copy from %d agreeing references out of %d with a %d-leaf mask'%(counts.max(),counts.sum(),change.get_n_leaves())

    bins=np.cumsum([np.size(g) for g in queries])
    ans=[m.reshape(np.shape(g)).tolist() for m,g in zip(np.split(pred,bins[:-1]),queries)]
    return desc,ans
