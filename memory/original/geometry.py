"""Induce a shared geometric operation from example grids, then apply to new inputs."""
import numpy as np
from itertools import product
from collections import Counter

def _d4(x):
    return (x,x[::-1],x[:,::-1],x[::-1,::-1],x.T,x.T[::-1],x.T[:,::-1],x.T[::-1,::-1])

def _mode(x):
    return int(np.bincount(x.ravel()).argmax())

def _box(mask):
    i,j=np.where(mask)
    if not len(i):return None
    return np.s_[i.min():i.max()+1,j.min():j.max()+1]

def _fit(inputs, outputs, examples):
    """Induce a deterministic palette. Unobserved colors retain their identity."""
    if any(v is None for v in inputs) or not all(t.shape==v.shape for v,t in zip(inputs,outputs)):return
    if all(np.array_equal(t,v) for t,v in zip(outputs,inputs)) and all(v.max()<=9 for v in inputs[examples:]):
        return 0,inputs[examples:]
    keys=np.concatenate([v.ravel() for v in inputs[:examples]])
    vals=np.concatenate([t.ravel() for t in outputs])
    lut=np.arange(max(10,int(keys.max())+1,max(int(v.max())+1 for v in inputs[examples:])))
    lut[keys]=vals
    if not np.array_equal(lut[keys],vals):return
    # A compound lookup table is conservative on unseen feature states.
    if any(v is None or lut[v].max()>9 for v in inputs[examples:]):return
    return np.count_nonzero(lut!=np.arange(len(lut))),[lut[v] for v in inputs[examples:]]

def _split(g,rows,cols):
    """Separate panels according to their count, allowing single cell separators."""
    h,w=g.shape
    if h%rows not in (0,rows-1) or w%cols not in (0,cols-1):return
    ph,pw=h//rows,w//cols
    if ph<1 or pw<1:return
    sy=ph+int(h%rows!=0)
    sx=pw+int(w%cols!=0)
    return np.stack([g[i*sy:i*sy+ph,j*sx:j*sx+pw] for i in range(rows) for j in range(cols)])

def _panel_ops(blocks):
    """Planar reductions. All inputs are stacks of disjoint equally sized panels."""
    n=len(blocks[0])
    yield 'most common', [np.argmax(np.stack([(a==c).sum(0) for c in range(10)]),0) for a in blocks]
    yield 'maximum',[a.max(0) for a in blocks]
    yield 'minimum',[a.min(0) for a in blocks]
    for i in range(n):
        yield 'slot '+str(i),[a[i] for a in blocks]
    for attr,measure in [
        ('colors',lambda a:len(np.unique(a))),
        ('horizontal symmetry',lambda a:np.count_nonzero(a!=a[:,::-1])),
        ('vertical symmetry',lambda a:np.count_nonzero(a!=a[::-1])),
        ('symmetries',lambda a:sum(np.array_equal(a,v) for v in _d4(a))),
        ('variation',lambda a:np.count_nonzero(a[1:]!=a[:-1])+np.count_nonzero(a[:,1:]!=a[:,:-1])),
        ('color concentration',lambda a:np.bincount(a.ravel()).max())]:
        values=[np.array([measure(a) for a in b]) for b in blocks]
        for op in ('min','max','unique'):
            def index(v):
                if op=='unique':
                    counts=Counter(v)
                    return int(np.argmin([counts[x] for x in v]))
                return int(np.argmax(v) if op=='max' else np.argmin(v))
            yield op+' '+attr,[a[index(v)] for a,v in zip(blocks,values)]
    for color in range(10):
        values=[(b==color).sum((1,2)) for b in blocks]
        for fun in [np.argmin,np.argmax]:
            yield fun.__name__+' count '+str(color),[b[fun(v)] for b,v in zip(blocks,values)]
    for tag,bg in [('zero',[0]*len(blocks)), ('mode',[_mode(a) for a in blocks]),
                   ('panel modes',[np.array([_mode(x) for x in a])[:,None,None] for a in blocks])]:
        masks=[b!=z for b,z in zip(blocks,bg)]
        for inv in [False,True]:
            def overlay(m,b):
                if inv:m,b=m[::-1],b[::-1]
                return np.take_along_axis(b,np.argmax(m,0)[None],axis=0)[0]
            yield tag+' overlay '+str(inv),[overlay(m,b) for m,b in zip(masks,blocks)]
        yield tag+' count',[m.sum(0) for m in masks]
        if n<=5:
            yield tag+' truth table',[(m*(1<<np.arange(n))[:,None,None]).sum(0) for m in masks]
    if n<=3:
        yield 'joint palette',[(b*(10**np.arange(n))[:,None,None]).sum(0) for b in blocks]

def _pool(g,rows,cols):
    b=_split(g,rows,cols)
    if b is None:return {}
    counts=np.stack([(b==c).sum((1,2)) for c in range(10)],axis=1)
    out={}
    out['majority']=counts.argmax(1)
    out['corner']=b[:,0,0]
    out['center']=b[:,b.shape[1]//2,b.shape[2]//2]
    out['distinct colors']=(counts>0).sum(1)
    out['minority']=np.where(counts==0,9999,counts).argmin(1)
    for bg in [0,_mode(g)]:
        fg=counts.copy()
        fg[:,bg]=0
        out['foreground '+str(bg==0)]=np.where(fg.max(1)==0,bg,fg.argmax(1))
        out['occupied '+str(bg==0)]=(fg.max(1)>0).astype(int)
        out['weight '+str(bg==0)]=fg.sum(1)
    return {k:v.reshape(rows,cols) for k,v in out.items()}

def _mosaic(xs,ys):
    """Construct a larger image from reflected copies in corresponding slots."""
    h,w=xs[0].shape
    H,W=ys[0].shape
    if H%h or W%w:return
    p,q=H//h,W//w
    if p*q<2 or p*q>64 or not all((p*a.shape[0],q*a.shape[1])==b.shape for a,b in zip(xs,ys)):return
    if any(p*a.shape[0]>30 or q*a.shape[1]>30 for a in xs):return
    yield 'tile',[np.tile(a,(p,q)) for a in xs]
    yield 'zoom',[a.repeat(p,axis=0).repeat(q,axis=1) for a in xs]
    variants=[_d4(a)+tuple(np.full_like(a,c) for c in range(10)) for a in xs]
    indices=[]
    for r,c in product(range(p),range(q)):
        def match(i):
            for x,y,v in zip(xs,ys,variants):
                m,n=x.shape
                if not np.array_equal(v[i],y[r*m:r*m+m,c*n:c*n+n]):return False
            return all(v[i].shape==x.shape for v,x in zip(variants,xs))
        i=next((i for i in range(18) if match(i)),None)
        if i is None:return
        indices.append(i)
    yield 'per-slot symmetry',[np.block([[v[indices[r*q+c]] for c in range(q)] for r in range(p)]) for v in variants]

def _masks(xs,ys):
    for bg in [0,None]:
        polys=[a!=(bg if bg is not None else _mode(a)) for a in xs]
        for flip in [0,1]:
            mats=[np.logical_xor(x,flip).astype(int) for x in polys]
            if all(b.shape==(a.shape[0]**2,a.shape[1]**2) for a,b in zip(xs,ys)) and all(max(a.shape)**2<=30 for a in xs):
                yield 'self mask outer',[np.kron(m,a) for m,a in zip(mats,xs)]
                yield 'self mask inner',[np.kron(a,m) for m,a in zip(mats,xs)]
        templates=[]
        for a in xs:
            crop=_box(a!=(bg if bg is not None else _mode(a)))
            if crop is None:break
            templates.append(a[crop])
        if len(templates)==len(xs) and all(b.shape==(a.shape[0]*p.shape[0],a.shape[1]*p.shape[1]) for a,p,b in zip(xs,templates,ys)) and all(max(np.array(a.shape)*p.shape)<=30 for a,p in zip(xs,templates)):
            yield 'cropped stamp',[np.kron(mask.astype(int),p) for mask,p in zip(polys,templates)]
    # A pattern of occupied input cells can control a bank of identical learned tiles.
    h,w=xs[0].shape
    H,W=ys[0].shape
    if H%h or W%w:return
    p,q=H//h,W//w
    if p*q<2 or not all(b.shape==(a.shape[0]*p,a.shape[1]*q) for a,b in zip(xs,ys)):return
    bank={}
    for a,b in zip(xs,ys):
        for c,v in zip(a.flat,_split(b,*a.shape)):
            if not np.array_equal(bank.setdefault(c,v),v):return
    if all(max(a.shape[0]*p,a.shape[1]*q)<=30 and all(c in bank for c in a.flat) for a in xs):
        yield 'symbol tiles',[np.block([[bank[c] for c in row] for row in a]) for a in xs]

def _period(g,mask,shape=None):
    """Find a small rectangular or sheared lattice consistent with all visible cells."""
    H,W=g.shape
    if shape is None:shape=g.shape
    y,x=np.where(~mask)
    if not len(x):return g
    vals=g[y,x]
    oy,ox=np.indices(shape)
    # Only compatible shifts can form a basis of the image's repeating lattice.
    def periods(a,h):
        limits=[]
        for d in range(1,len(a)):
            if not np.any((a[d:]!=a[:-d]) & ~h[d:] & ~h[:-d]):limits.append(d)
        return limits+[len(a)]
    ph=periods(g,mask)
    pw=periods(g.T,mask.T)
    def attempt(keys,out):
        lut=np.full(int(max(keys.max(),out.max()))+1,-1)
        lut[keys]=vals
        if np.array_equal(lut[keys],vals) and lut[out].min()>=0:return lut[out]
    for h,w in sorted(product(ph,pw),key=lambda a:a[0]*a[1]):
        if h*w>len(vals):break
        r=attempt((y%h)*w+x%w,(oy%h)*w+ox%w)
        if r is not None:return r
    for v in [1,-1,2,-2,3,-3]:
        for p in range(2,min(max(H,W),len(vals))+1):
            r=attempt((y*v+x)%p,(oy*v+ox)%p)
            if r is not None:return r
    return g

def _reflection(g,mask):
    """Fill an occlusion by valid reflections, including axes offset from grid center."""
    if not mask.any():return g
    h,w=g.shape
    rr,cc=np.indices(g.shape)
    cand=[]
    for a,b in [(h-1-rr,cc),(rr,w-1-cc),(h-1-rr,w-1-cc),(cc,rr),(w-1-cc,h-1-rr)]:
        cand.append((a,b))
    for axis in range(2):
        d=g.shape[axis]
        for k in range(2,2*d-3):
            cand.append((k-rr,cc) if axis==0 else (rr,k-cc))
    pred=g.copy()
    blank=mask.copy()
    compatible=[]
    for a,b in cand:
        ok=(a>=0)&(a<h)&(b>=0)&(b<w)
        if (ok&mask).sum()==0:continue
        a=a%h;b=b%w
        seen=ok&~mask&~mask[a,b]
        if np.any(seen&(g!=g[a,b])):continue
        compatible.append((int(seen.sum()),a,b,ok))
    for _,a,b,ok in sorted(compatible,key=lambda t:-t[0]):
        valid=ok&blank&~blank[a,b]
        pred[valid]=pred[a[valid],b[valid]]
        blank[valid]=False
        if not blank.any():break
    return pred

def _row_patterns(g,mask):
    result=g.copy()
    for j,row in enumerate(g):
        ix=np.flatnonzero(~mask[j])
        if not len(ix):continue
        for d in range(1,len(row)+1):
            lut=np.full(d,-1)
            lut[ix%d]=row[ix]
            if lut.min()>=0 and np.array_equal(lut[ix%d],row[ix]):
                result[j]=lut[np.arange(len(row))%d]
                break
    return result

def _symmetric(g,bg,indices):
    r=g.copy()
    for k in indices:
        a=_d4(r)[k]
        if a.shape!=r.shape:return
        r=np.where(r==bg,a,r)
    return r

def _restoration(xs,ys):
    """Choose missing-color indicators on training pairs, then apply to all grids."""
    same=all(g.shape==y.shape for g,y in zip(xs,ys))
    if same:
        changes=[np.unique(g[g!=y]) for g,y in zip(xs,ys)]
        if any(len(ch)>1 for ch in changes):return
        constants={int(i) for cs in changes for i in cs}
        candidates=[None,'rare']
        if len(constants)==1:candidates.insert(0,constants.pop())
    else:
        candidates=[0,None,'rare',*range(1,10)]
    for key in candidates:
        def getmask(g):
            if key is None:return g==_mode(g)
            if key=='rare':
                cnt=np.bincount(g.ravel())
                return g==np.where(cnt==0,9999,cnt).argmin()
            return g==key
        masks=[getmask(g) for g in xs]
        if not all(m.any() for m in masks):continue
        if same:
            if any(np.any((g!=y)&~m) for g,y,m in zip(xs,ys,masks)):continue
            boxes=[np.s_[:,:]]*len(xs)
        else:
            boxes=[_box(m) for m in masks]
            if any(g[b].shape!=y.shape for g,b,y in zip(xs,boxes,ys)):continue
        for name,f in [('periodic',_period),('reflect',_reflection),('rowwise',_row_patterns),('columnwise',lambda g,m:_row_patterns(g.T,m.T).T)]:
            fit=[]
            for i,(g,m,b) in enumerate(zip(xs,masks,boxes)):
                expected=f(g,m)[b]
                if i<len(ys) and not np.array_equal(expected,ys[i]):break
                fit.append(expected)
            else:yield name+' inpainting',fit
        if same:
            pairs=[(1,),(2,),(3,),(4,),(5,),(6,),(7,),(1,2),(2,1),(5,3),(1,2,4)]
            for axes in pairs:
                result=[_symmetric(g,int(g[m][0]),axes) for g,m in zip(xs,masks)]
                if all(v is not None for v in result):yield 'symmetry '+str(axes),result

def _expand_period(xs,ys):
    dims=[]
    for axis in (0,1):
        targets=[t.shape[axis] for t in ys]
        options=[]
        for f in [lambda g:g.shape[axis],lambda g:g.shape[1-axis],lambda g:g.shape[axis]+targets[0]-xs[0].shape[axis],lambda g:targets[0]]:
            ds=[f(g) for g in xs]
            if ds[:len(ys)]==targets and min(ds)>0 and max(ds)<=30 and ds not in options:options.append(ds)
        dims.append(options)
    for hs,ws in product(*dims):
        yield 'rectangular repeat',[_period(g,np.zeros_like(g,dtype=bool),(h,w)) for g,h,w in zip(xs,hs,ws)]

def _generate(xs,ys):
    a,b=xs[0],ys[0]
    H,W=a.shape;h,w=b.shape
    if H<h or W<w:
        yield from _mosaic(xs,ys)
        yield from _masks(xs,ys)
        yield from _expand_period(xs,ys)
    if H>h or W>w:
        if H>=h and W>=w and h*w>1 and all(y.shape==(h,w) for y in ys):
            pool=[_pool(x,h,w) for x in xs]
            for name in pool[0]:
                if all(name in d for d in pool):
                    yield 'summarize panels '+name,[d[name] for d in pool]
        for rows,cols in product(range(1,7),repeat=2):
            if not 2<=rows*cols<=16 or (H//rows,W//cols) not in ((h,w),(w,h)):continue
            blocks=[_split(g,rows,cols) for g in xs]
            if any(x is None for x in blocks):continue
            for name,vals in _panel_ops(blocks):
                for k in range(8):
                    if k>=4 and vals[0].shape[::-1]!=(h,w):continue
                    if k<4 and vals[0].shape!=(h,w):continue
                    yield f'panels {rows}x{cols} {name} symmetry {k}',[_d4(v)[k] for v in vals]
    if H>=h and W>=w:
        yield from _restoration(xs,ys)
        yield from _rooms(xs,ys)
        yield from _joins(xs,ys)

def solve(train,queries):
    """Return a verified program name and one prediction per query, or abstain."""
    xs=[np.asarray(p['input'],dtype=int) for p in train]+[np.asarray(x,dtype=int) for x in queries]
    ys=[np.asarray(p['output'],dtype=int) for p in train]
    best=None
    for name,values in _generate(xs,ys):
        result=_fit(values,ys,len(ys))
        if result is None:continue
        score,chosen=result
        if best is None or score<best[0]:best=score,name,chosen
        if score==0:break
    if best is None:return None,None
    return 'Geometry '+best[1]+(' + palette' if best[0] else ''),[x.tolist() for x in best[2]]

def _partitions(g,c):
    """Identify maximal nonseparator bands in a grid with lines of color c."""
    axes=[]
    for axis in [1,0]:
        mask=(g!=c).any(axis)
        ends=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
        if not len(ends):return
        axes.append([slice(a,b) for a,b in zip(ends[::2],ends[1::2])])
    return axes

def _rooms(xs,ys):
    same=all(a.shape==b.shape for a,b in zip(xs,ys))
    def colors(g):
        return set(g[(g==g[:,:1]).all(1),0])|set(g[0,(g==g[:1]).all(0)])
    choices=[colors(g) for g in xs]
    if not all(choices):return
    colorsets=[[int(c)]*len(xs) for c in sorted(set.intersection(*choices))]
    colorsets.append([max(sorted(c),key=lambda k:np.count_nonzero(g==k)) for c,g in zip(choices,xs)])
    for palette in colorsets:
        parts=[_partitions(g,c) for g,c in zip(xs,palette)]
        if any(p is None or len(p[0])*len(p[1])<=1 for p in parts): continue
        if not same:
            if not all((len(p[0]),len(p[1]))==y.shape for p,y in zip(parts,ys)):continue
            for name,f in [('room mode',_mode),('room count',lambda a:np.count_nonzero(a)),('room occupancy',lambda a:int(a.any())),('room maximum',np.max),('room minimum',np.min)]:
                yield name,[np.array([[f(g[i,j]) for j in cols] for i in rows],dtype=int) for g,(rows,cols) in zip(xs,parts)]
            continue
        if len({(len(r),len(c)) for r,c in parts})==1:
            shape=tuple(map(len,parts[0]))
            if np.prod(shape)<=36:
                def numbered(g,p):
                    out=np.zeros_like(g)
                    for z,ij in enumerate(product(*p)):out[ij]=z+1
                    return out
                yield 'numbered rooms',[numbered(g,p) for g,p in zip(xs,parts)]
        stamps=[{g[ij].shape for ij in product(*p)} for g,p in zip(xs,parts)]
        if any(len(shapes)!=1 for shapes in stamps):continue
        for bg in (0,None):
            for rot in ('same','rotate','mirror','turn'):
                out=[]
                for g,(rows,cols) in zip(xs,parts):
                    empty=_mode(g) if bg is None else bg
                    blocks=[g[ij] for ij in product(rows,cols)]
                    merged=np.full_like(blocks[0],empty)
                    for b in blocks:merged=np.where(merged==empty,b,merged)
                    dest=g.copy()
                    for z,ij in enumerate(product(rows,cols)):
                        a,b=divmod(z,len(cols))
                        idx={'same':0,'rotate':(z%2)*3,'mirror':a%2+2*(b%2),'turn':[0,6,3,5][z%4]}[rot]
                        v=_d4(merged)[idx]
                        if v.shape!=dest[ij].shape:break
                        dest[ij]=v
                    else:out.append(dest)
                if len(out)==len(xs):yield 'propagate across rooms '+rot,out
        for k in range(8):
            def conserve(g,part):
                slots=list(product(*part))
                bank=list(map(lambda ij:g[ij],slots))
                if k>=4 and bank[0].shape!=bank[0].T.shape:return
                master=max(bank,key=lambda a:len(np.unique(a)))
                out=g.copy()
                for ij in slots:
                    if np.all(g[ij]==g[ij][0,0]):
                        out[ij]=_d4(master)[k]
                return out
            values=[conserve(g,part) for g,part in zip(xs,parts)]
            if all(x is not None for x in values):yield 'fill empty rooms '+str(k),values

def _joins(xs,ys):
    if not all(a.shape==b.shape for a,b in zip(xs,ys)):return
    # Connect aligned anchors. The palette may encode intersections as a new color.
    for bg in [0,None]:
        def segments(g,axis):
            z=g if axis==0 else g.T
            empty=bg if bg is not None else _mode(g)
            filled=np.zeros_like(z)-1
            for row,line in enumerate(z):
                for h in np.unique(line):
                    if h==empty:continue
                    ix=np.flatnonzero(line==h)
                    if len(ix)>=2:filled[row,ix[0]:ix[-1]+1]=h
            return filled if axis==0 else filled.T
        horizontal=[segments(g,0) for g in xs]
        vertical=[segments(g,1) for g in xs]
        for h,v in [(horizontal,vertical),(vertical,horizontal)]:
            for key in ('both','single','crossing','fixed crossing'):
                def draw(g,x,y):
                    empty=bg if bg is not None else _mode(g)
                    out=np.where(x>=0,x,np.where(y>=0,y,g)) if key!='single' else np.where(x>=0,x,g)
                    if key in ('crossing','fixed crossing'):
                        out=np.where((x>=0)&(y>=0),10 if key=='crossing' else g,out)
                    return np.where(g==empty,out,g)
                yield 'connect anchors '+key,[draw(g,x,y) for g,x,y in zip(xs,h,v)]
    # Use row/column parity or a diagonal phase, while retaining foreground colors.
    for period in range(2,6):
        for a,b in [(1,1),(1,-1),(1,0),(0,1)]:
            def phase(g):
                y,x=np.indices(g.shape)
                return np.where(g==0,10+(y*a+x*b)%period,g)
            yield 'coordinate pattern '+str((period,a,b)),[phase(g) for g in xs]
