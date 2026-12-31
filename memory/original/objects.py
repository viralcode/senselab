"""ARC object hypotheses, fitted anew from one puzzle's demonstration grids.

The search uses grid partitions, invariant masks, relational and geometric
properties, and operations on object pixels. No task lookup or test answers.
"""
from collections import Counter
import numpy as np
from scipy import ndimage as ndi

CROSS=ndi.generate_binary_structure(2,1)
FULL=np.ones((3,3),bool)

def _bbox(mask):
    i,j=mask.nonzero()
    return (slice(i.min(),i.max()+1),slice(j.min(),j.max()+1))

def _counts(g): return np.bincount(g.ravel(),minlength=10)
def _freq(g):
    hist=_counts(g)
    return [int(i) for i in hist.argsort(kind='stable')[::-1] if hist[i]]

def partitions(g, same):
    """Different parsings may split by gaps or by color."""
    hist=_counts(g)
    colors=np.flatnonzero(hist)
    if len(colors)<2: return
    backgrounds=[int(hist.argmax())]
    if hist[0] and backgrounds[0]!=0: backgrounds.append(0)
    for bg in backgrounds:
        key='mode' if bg==backgrounds[0] else 'black'
        mask=g!=bg
        for name,spec in [('blob',mask),('single',None),('space',~mask)]:
            if name=='space' and not same:continue
            for n,neigh in [(4,CROSS),(8,FULL)]:
                if spec is None:
                    idx=np.zeros(g.shape,int)
                    total=0
                    for c in colors:
                        if c==bg:continue
                        v,num=ndi.label(g==c,neigh)
                        idx[v!=0]=v[v!=0]+total
                        total+=num
                else:idx,total=ndi.label(spec,neigh)
                if total and total<=80:
                    yield f'{key}.{name}{n}',bg,idx,total
        idx=np.zeros(g.shape,int)
        for i,c in enumerate(colors[colors!=bg]):idx[g==c]=i+1
        yield key+'.palette',bg,idx,len(colors)-1
        if not same:
            # Components exposed by removing a separator color instead of the background.
            for c in colors:
                if c==bg:continue
                idx,total=ndi.label(g!=c,CROSS)
                if 2<=total<=32:yield 'separate.'+str(c),int(c),idx,total
            idx,total=ndi.label(mask,CROSS)
            rows=mask.any(1);cols=mask.any(0)
            idx,total=ndi.label(rows[:,None]&cols[None,:])
            if 2<=total<=32:yield key+'.panels',bg,idx,total

def _finger(mask):
    return mask.shape,mask.tobytes()

def _objects(g,idx,bg):
    boxes=ndi.find_objects(idx)
    H,W=g.shape
    out=[]
    for i,s in enumerate(boxes,1):
        pix=idx[s]==i;h,w=pix.shape
        r,c=s[0].start,s[1].start
        a=int(pix.sum())
        hist=_counts(g[s][pix]);color=int(hist.argmax())
        left=min(c,W-c-w);top=min(r,H-r-h)
        close=ndi.binary_fill_holes(pix)&~pix if min(h,w)>=3 and a>=4 else None
        identity=_finger(pix)
        if a==1:canonical=identity
        else:
            canonical=min(_finger(x) for v in [pix,pix.T] for x in (v,v[::-1],v[:,::-1],v[::-1,::-1]))
        sym=(_finger(pix[:,::-1])==identity)+2*(_finger(pix[::-1])==identity)
        obj=dict(area=a,height=h,width=w,box=h*w,solid=(a==h*w),
                 aspect=np.sign(h-w),square=(h==w),density=a/(h*w),
                 border=min(left,top)==0,edge=min(left,top),center=abs(2*c+w-W)+abs(2*r+h-H),
                 position=r*W+c,top=r,left=c,orientation=sym,symmetric=bool(sym),
                 symmetryCount=(sym&1)+(sym>>1),rotation=_finger(pix[::-1,::-1])==identity,
                 colors=np.count_nonzero(hist),mode=color,minor=a-int(hist[color]),
                 holes=0 if close is None else ndi.label(close)[1],
                 hole_area=0 if close is None else int(close.sum()),
                 shape=identity,canonical=canonical,
                 pattern=_finger(np.where(pix,g[s],bg)),
                 inside=np.count_nonzero((g[s]!=bg)&~pix),
                 filled_corner=int(pix[0,0])+int(pix[0,-1])+int(pix[-1,0])+int(pix[-1,-1]))
        out.append(obj)
    for k in ['canonical','shape','pattern','area','box','mode','orientation','colors']:
        freq=Counter(o[k] for o in out)
        for o in out:o['freq_'+k]=freq[o[k]]
    for k in ['area','box','height','width','density','mode','top','left','holes']:
        rank={v:i for i,v in enumerate(sorted(set(o[k] for o in out)))}
        for o in out:
            o['rank_'+k]=rank[o[k]];o['reverse_'+k]=len(rank)-1-rank[o[k]]
    return boxes,out

def _selectors(objects):
    """Selector returns a set of object indices, including ties."""
    yield 'all',tuple(range(len(objects)))
    if len(objects)<2:return
    for feat in ['area','freq_canonical','freq_shape','freq_pattern','freq_mode','colors','holes',
                 'inside','box','minor','symmetryCount','edge','density','height','width','orientation',
                 'square','center','solid','freq_area','freq_box','freq_orientation','freq_colors',
                 'rotation','hole_area','filled_corner','top','left','mode','position']:
        vals=[o[feat] for o in objects]
        lo=min(vals);hi=max(vals)
        if lo==hi:continue
        for kind,value in [('min',lo),('max',hi)]:
            yield kind+'.'+feat,tuple(i for i,v in enumerate(vals) if v==value)

def _orient(a):
    for k,b in [('raw',a),('transpose',a.T)]:
        yield k,b;yield k+'.flipUD',b[::-1];yield k+'.flipLR',b[:,::-1];yield k+'.rotate180',b[::-1,::-1]

def _crop(g,bg,ids,boxes,objects,target=None):
    # Return views. Each object is transformed just once per segmentation.
    cache={}
    for name,selected in _selectors(objects):
        # Repeated instances of one pattern represent a single type.
        if len(selected)>1 and len({objects[i]['pattern'] for i in selected})>1:continue
        i=selected[0]
        if i not in cache:
            s=boxes[i];a=g[s];pix=ids[s]==i+1
            variants={}
            options=[('box',a),('mask',np.where(pix,a,bg)),('binary',pix.astype(g.dtype)),
                     ('inverse',np.where(pix,bg,objects[i]['mode'])),
                     ('uniform',np.where(pix,objects[i]['mode'],bg)),
                     ('solid',np.full_like(a,objects[i]['mode']))]
            colors=_freq(a[pix])
            if len(colors)==2:
                u,v=colors
                options.append(('swap',np.where(pix,np.where(a==u,v,u),bg)))
                options.append(('common',np.where(a==u,u,bg)))
            if a.shape[0]>=2:
                h=a.shape[0]//2
                if 2*h==a.shape[0] and 2*(a.shape[1]//2)==a.shape[1]:
                    options.append(('corner',a[:h,:a.shape[1]//2]))
            if min(a.shape)>2:options.append(('interior',a[1:-1,1:-1]))
            for op,grid in options:
                if target is not None and sorted(grid.shape)!=sorted(target):continue
                for k,t in _orient(grid):
                    if target is None or t.shape==target:variants[op+'.'+k]=t
            cache[i]=variants
        for op,v in cache[i].items():yield name+'.'+op,v

def _paint_masks(g,bg,idx,boxes,objects):
    # A candidate may affect every object or all instances with an extreme property.
    cache={}
    for name,selected in _selectors(objects):
        if selected not in cache:
            mask=np.zeros_like(g,bool);rect=mask.copy()
            for i in selected:
                s=boxes[i];mask[s]|=(idx[s]==i+1);rect[s]=True
            cache[selected]=[('pixels',mask),('except',(idx!=0)&~mask),('rectangle',rect),
                             ('inside',rect&(g==bg)),('missing',rect&~mask)]
        for op,mask in cache[selected]:yield name+'.'+op,mask

def _recolor(grids,targets,labels,attrs):
    """An induction step: one object property predicts its replacement color."""
    palette=[]
    for g,t,idx,objects in zip(grids,targets,labels,attrs):
        if np.any((g!=t)&(idx==0)):return
        pix=[]
        for i,o in enumerate(objects,1):
            m=idx==i
            if np.array_equal(g[m],t[m]):pix.append(-1)
            elif np.all(t[m]==t[m][0]):pix.append(int(t[m][0]))
            else:return
        palette.extend(zip(objects,pix))
    if not any(c>=0 for o,c in palette):return
    keys=['area','holes','border','freq_canonical','freq_shape','freq_mode','aspect','orientation',
          'symmetric','rotation','solid','square','colors','mode','rank_area','reverse_area','rank_box',
          'rank_left','rank_top','rank_density','height','width','box','density','shape','canonical','pattern']
    for k in keys:
        rule={}
        for o,c in palette:
            if rule.setdefault(o[k],c)!=c:break
        else:
            if len(rule)<=10:yield k,rule

def _render(g,idx,objects,key,table):
    result=g.copy()
    for j,o in enumerate(objects,1):
        value=table.get(o[key],-1)
        if value>=0:result[idx==j]=value
    return result

def _object_ops(g,bg,idx,boxes,objs):
    mask=idx!=0
    inside=ndi.binary_fill_holes(mask)&~mask
    yield 'holes',inside
    for direction,struct in (('cross',CROSS),('eight',FULL)):
        yield 'expand.'+direction,ndi.binary_dilation(mask,structure=struct)&~mask
        yield 'edge.'+direction,mask&~ndi.binary_erosion(mask,structure=struct)
    rect=np.zeros_like(mask);outline=rect.copy();core=rect.copy();corners=rect.copy()
    for s in boxes:
        rect[s]=True
        v=outline[s];v[[0,-1],:]=True;v[:,[0,-1]]=True
        v=corners[s];v[0,0]=v[-1,0]=v[0,-1]=v[-1,-1]=True
        core[s][1:-1,1:-1]=True
    for name,m in [('outline',outline),('corners',corners),('inner',core)]:
        yield name,m;yield name+'.empty',m&(g==bg)

def _fit_masks(g,t,masks):
    diff=g!=t
    if not diff.any():return
    new=t[diff][0]
    if not np.all(t[diff]==new):return
    # Exact equality to changed region modulo pixels already in the target color.
    for key,mask in masks:
        if np.array_equal(diff,mask&(g!=new)):yield key,int(new)

def _move(g,bg,idx,boxes,objects):
    for kind,transform in [('flipLR',lambda x:x[:,::-1]),('flipUD',lambda x:x[::-1]),
                           ('rotate180',lambda x:x[::-1,::-1]),('transpose',lambda x:x.T)]:
        o=g.copy();legal=True
        for s in boxes:
            a=transform(g[s])
            if a.shape!=o[s].shape:legal=False;break
            o[s]=a
        if legal:yield 'local.'+kind,o
    if not np.any((g!=bg)&(idx!=0)):return
    centers=np.array([[s[0].start+s[0].stop-1,s[1].start+s[1].stop-1] for s in boxes])
    if len(objects)==2:
        for feat in ('area','position','mode'):
            if objects[0][feat]==objects[1][feat]:continue
            for which in ('smaller','larger'):
                i=int((objects[1][feat]<objects[0][feat])==(which=='smaller'))
                delta=centers[1-i]-centers[i]
                for kind,d in [('step',np.sign(delta)),('center',delta//2)]:
                    src=idx==i+1;m=np.roll(src,d,(0,1))
                    x=g.copy();x[src]=bg;x[m]=np.roll(g,d,(0,1))[m]
                    yield which+'.'+feat+'.'+kind,x
    for axis in [0,1]:
        for direction in [-1,1]:
            out=g.copy()
            for i,s in enumerate(boxes):
                origin=idx==i+1
                d=-s[axis].start if direction==-1 else g.shape[axis]-s[axis].stop
                out[origin]=bg
                dest=np.roll(origin,d,axis)
                out[dest]=np.roll(g,d,axis)[dest]
            yield f'align.{axis}.{direction}',out

def _periodic(g,missing):
    """Reconstruct unknown tiles using the smallest consistent period."""
    H,W=g.shape
    r,c=np.where(g!=missing)
    if not len(r):return None
    colors=g[r,c]
    heights=[d for d in range(1,H+1) if d==H or not np.any((g[d:]!=g[:-d])&(g[d:]!=missing)&(g[:-d]!=missing))]
    widths=[d for d in range(1,W+1) if d==W or not np.any((g[:,d:]!=g[:,:-d])&(g[:,d:]!=missing)&(g[:,:-d]!=missing))]
    for h,w in sorted(((h,w) for h in heights for w in widths if h*w<=len(r)),key=lambda z:z[0]*z[1]):
        tile=np.full((h,w),-1)
        tile[r%h,c%w]=colors
        if (tile<0).any() or not np.array_equal(tile[r%h,c%w],colors):continue
        return np.tile(tile,((H+h-1)//h,(W+w-1)//w))[:H,:W]
    return None

def _recover(g,missing):
    mask=g==missing
    if not mask.any():return
    for op,dst in _orient(g):
        if op=='raw' or dst.shape!=g.shape:continue
        h=np.where(mask,dst,g)
        if not (h==missing).any():yield 'mirror.'+op,h
    p=_periodic(g,missing)
    if p is not None:yield 'tile',p

def _extend(g,bg):
    """Complete line segments, parallel projections, and motion under gravity."""
    for ax in [0,1]:
        a=g if ax==0 else g.T
        b=a.copy()
        for row in b:
            p=np.flatnonzero(row!=bg)
            if len(p)>=2 and row[p[0]]==row[p[-1]]:row[p[0]:p[-1]+1]=row[p[0]]
        yield 'join.outer.'+str(ax),b if ax==0 else b.T
        for kind in ['low','high']:
            u=np.full_like(a,bg)
            for i,row in enumerate(a):
                x=row[row!=bg]
                if x.size:
                    if kind=='low':u[i,:len(x)]=x
                    else:u[i,-len(x):]=x
            yield 'gravity.'+str(ax)+kind,u if ax==0 else u.T
    for mode in ('join','project'):
        h=g.copy();v=g.copy()
        for col in np.unique(g):
            if col==bg:continue
            m=g==col
            for source,dest in [(m,h),(m.T,v.T)]:
                if mode=='join':dest[np.maximum.accumulate(source,1) & np.maximum.accumulate(source[:,::-1],1)[:,::-1]]=col
                else:dest[source.any(1)]=col
        for key,u in [('h',h),('v',v),('both',np.where(h!=bg,h,v))]:
            yield mode+'.'+key,u

def _intersection(generators,targets):
    keep=None
    for stream,t in zip(generators,targets):
        tmp={k for k,g in stream if (keep is None or k in keep) and np.array_equal(g,t)}
        if not tmp:return set()
        keep=tmp
    return keep

def _color_map(parts,targets):
    lookup={}
    for y,t in zip(parts,targets):
        if y.shape!=t.shape:return None
        for pair in np.unique(y*10+t):
            k,v=divmod(int(pair),10)
            if lookup.setdefault(k,v)!=v:return None
    lut=np.arange(10)
    for k,v in lookup.items():lut[k]=v
    return lut

def _match_masks(fun,args,grids,targets):
    keep=None;colors=[]
    for a,g,t in zip(args,grids,targets):
        if np.array_equal(g,t):continue
        fitted=dict(_fit_masks(g,t,fun(*a)))
        keep=set(fitted) if keep is None else keep&set(fitted)
        if not keep:return
        colors.append((next(iter(fitted.values())),a[1],_freq(g)))
    if not keep:return
    # Derive a constant or relative paint color, preferring erasure.
    palette=[]
    if all(v==bg for v,bg,_ in colors):palette.append(('background',lambda a:a[1]))
    if len(set(v for v,bg,r in colors))==1:palette.append((str(colors[0][0]),lambda a:colors[0][0]))
    if all(v==f[-1] for v,bg,f in colors):palette.append(('minority',lambda a:_freq(a[0])[-1]))
    # Validate unchanged examples too.
    if not palette:return
    stores=[dict(fun(*a)) for a in args]
    for key in sorted(keep,key=lambda k:(len(k),k)):
        if not all(key in z for z in stores):continue
        for name,c in palette:
            candidate=[np.where(z[key],c(a),a[0]) for z,a in zip(stores,args)]
            if all(np.array_equal(y,t) for y,t in zip(candidate,targets)):
                yield key+'='+name,candidate[len(targets):]
                return


def _summaries(g,bg,idx,boxes,objs):
    """Compress a group of objects into a list, histogram or layered composite."""
    freq=_freq(g)
    fg=[k for k in freq if k!=bg]
    if not fg:return
    n=len(objs)
    h,w=g.shape
    if 1<=n<=30:
        for feature in ['area','mode','top','left','box','height','width','position']:
            for reverse in (False,True):
                order=sorted(range(n),key=lambda i:objs[i][feature],reverse=reverse)
                colors=[objs[i]['mode'] for i in order]
                name=feature+('.desc' if reverse else '.asc')
                yield name+'.row',np.array([colors])
                yield name+'.column',np.array([colors]).T
        for c in [fg[0],fg[-1]]:
            yield ('dominant' if c==fg[0] else 'minor')+'.diagonal',np.where(np.eye(n,dtype=bool),c,bg)
    for i,(s,o) in enumerate(zip(boxes,objs)):
        if n<=1 or not (o['area']==max(m['area'] for m in objs) or o['area']==min(m['area'] for m in objs)):continue
        c=o['mode']
        hi=o['area']==max(m['area'] for m in objs)
        if sum(m['area']==o['area'] for m in objs)>1:continue
        for dim,f in [('area',o['area']),('height',o['height']),('width',o['width'])]:
            if f<=9:yield ('max' if hi else 'min')+'.solid.'+dim,np.full((f,f),c)
    # Overlay aligned layers, optionally anchoring smaller pieces at different sides.
    H=max(o['height'] for o in objs)
    W=max(o['width'] for o in objs)
    if n>=2:
        for side in (0,1,2):
            result=np.full((H,W),bg)
            for i,s in enumerate(boxes):
                m=idx[s]==i+1
                a,b=m.shape
                dh=(H-a)*side//2;dw=(W-b)*side//2
                result[dh:dh+a,dw:dw+b][m]=g[s][m]
            yield 'merge.'+str(side),result
        # Shape templates can be distributed across multiple connected components.
        for feature in ['shape','pattern','canonical','mode']:
            hist=Counter(o[feature] for o in objs)
            ordered=hist.most_common()
            if len(ordered)<2:continue
            for tag,j in [('common',0),('rare',-1)]:
                if ordered[j][1]==ordered[1 if not j else -2][1]:continue
                target=ordered[j][0]
                cohort=[i for i,o in enumerate(objs) if o[feature]==target]
                i=cohort[0]
                yield tag+'.'+feature+'.mask',np.where(idx[boxes[i]]==i+1,g[boxes[i]],bg)
                yield tag+'.'+feature+'.color',np.array([[objs[i]['mode']]])

def _global(g,bg):
    fg=[c for c in _freq(g) if c!=bg]
    if not fg:return
    mask=g!=bg
    rows,cols=mask.any(1),mask.any(0)
    H,W=g.shape
    for k,colors in [('counts',fg),('all',_freq(g))]:
        for reverse in (False,True):
            arr=colors[::-1] if reverse else colors
            yield k+str(reverse)+'.row',np.array([arr]);yield k+str(reverse)+'.col',np.array([arr]).T
    for k,c in [('major',fg[0]),('minor',fg[-1]),('all',bg)]:
        yield k+'.constant',np.full(g.shape,c)
        yield k+'.color',np.array([[c]])
        n=int((g==c).sum())
        if n<=30:
            yield k+'.count.x',np.full((1,n),c);yield k+'.count.y',np.full((n,1),c)
            yield k+'.diagonal',np.where(np.eye(n,dtype=bool),c,bg)
    if rows.any() and cols.any():
        s=_bbox(mask)
        t=g[s]
        yield 'horizontal-strip',t[:1]
        yield 'vertical-strip',t[:,:1]
        a,b=t.shape
        if a==b and a<=15:
            yield 'concatLR',np.hstack((t,t[:,::-1]))
            yield 'concatUD',np.vstack((t,t[::-1]))
        yield 'collapse-empty',g[rows][:,cols]
        for k,c in [('major',fg[0]),('minor',fg[-1])]:
            yield k+'.paint-mask',np.where(t!=bg,c,bg)
            yield k+'.crop-only',np.where(t==c,c,bg)
    for v in [False,True]:
        view=g.T if v else g
        for i in [0,-1]:
            for j in [0,-1]:
                k='outer.'+str((v,i,j))
                c=view[i,j]
                yield k+'.padded',np.full(g.shape,c)
    for key,v in _orient(g):
        if v.shape==g.shape:
            yield 'unite.'+key,np.where(mask,g,v)
    if mask.sum()<g.size//2:
        for n,struct in [(4,CROSS),(8,FULL)]:
            v,k=ndi.label(mask,struct)
            if k<1 or k>100:continue
            bounds=ndi.find_objects(v)
            # Fill each box from its own color, even if other boxes vary in color.
            box=g.copy();frame=g.copy();center=g.copy();inner=g.copy()
            for s in bounds:
                a=g[s]
                f=a[a!=bg]
                c=_counts(f).argmax();h,w=a.shape
                b=box[s];b[b==bg]=c
                frame[s][[0,-1],:]=c;frame[s][:,[0,-1]]=c
                center[s][h//2,w//2]=c
                inner[s][1:-1,1:-1]=c
            for name,t in [('box',box),('frame',frame),('center',center),('inner',inner)]:
                yield name+'.'+str(n),t

def _rays(g,bg):
    """Draw whole families of rays from visible objects, inferring ink later."""
    fg=g!=bg
    if not fg.any():return
    h,w=g.shape
    rows=np.broadcast_to(fg.any(1)[:,None],g.shape)
    cols=np.broadcast_to(fg.any(0),g.shape)
    yield 'rows',rows
    yield 'cols',cols
    yield 'cross',rows|cols
    yield 'meet',rows&cols
    yield 'horizontal-span',np.maximum.accumulate(fg,1)&np.maximum.accumulate(fg[:,::-1],1)[:,::-1]
    yield 'vertical-span',np.maximum.accumulate(fg,0)&np.maximum.accumulate(fg[::-1],0)[::-1]
    yield 'left',np.maximum.accumulate(fg[:,::-1],1)[:,::-1]
    yield 'right',np.maximum.accumulate(fg,1)
    yield 'up',np.maximum.accumulate(fg[::-1],0)[::-1]
    yield 'down',np.maximum.accumulate(fg,0)
    r,c=np.indices(g.shape)
    down=np.isin(r-c,(r-c)[fg]);up=np.isin(r+c,(r+c)[fg])
    yield 'diag',down
    yield 'antidiag',up
    yield 'diagonals',down|up
    yield 'eight',down|up|rows|cols
    near=ndi.binary_dilation(fg,structure=CROSS)
    yield 'neighborhood',near
    yield 'neighborhood-diagonal',ndi.binary_dilation(fg,structure=FULL^CROSS)
    for name,grid in _orient(fg):
        if grid.shape==fg.shape:yield 'mirror.'+name,grid

def _special(grids,targets):
    n=len(targets)
    for name,f in [('black',lambda g:0),('mode',lambda g:int(_counts(g).argmax()))]:
        if any(not (g==f(g)).any() for g in grids):continue
        args=[(g,f(g)) for g in grids]
        def masks(g,bg):
            for k,m in _rays(g,bg):
                yield k+'.empty',m&(g==bg)
                yield k,m
        for k,out in _match_masks(masks,args,grids,targets):return name+'.rays.'+k,out
    return None,None

def _proposal(grids,targets):
    n=len(targets);same=all(np.array_equal(g.shape,t.shape) for g,t in zip(grids,targets))
    if same:
        # Complete damaged grids, preserving observed parts.
        masks=[set(g[g!=t].tolist()) for g,t in zip(grids,targets)]
        if any(masks) and all(len(m)<=1 for m in masks):
            modes=[('color'+str(k),lambda g,k=k:k) for k in sorted(set.union(*masks))]
            modes += [('background',lambda g:int(_counts(g).argmax())),('rarest',lambda g:_freq(g)[-1])]
            for mode,m in modes:
                if not all(not mask or m(g) in mask for g,mask in zip(grids,masks)):continue
                stream=lambda g:_recover(g,m(g))
                keep=_intersection(map(stream,grids),targets)
                for key in sorted(keep):
                    result=[dict(stream(g)).get(key) for g in grids[n:]]
                    if all(y is not None for y in result):return 'complete.'+mode+'.'+key,result
        for name,func in [('mode',lambda g:int(_counts(g).argmax())),('black',lambda g:0)]:
            keep=_intersection((_extend(g,func(g)) for g in grids),targets)
            for key in sorted(keep):
                return name+'.'+key,[dict(_extend(g,func(g)))[key] for g in grids[n:]]
    for name,func in [('black',lambda g:0),('mode',lambda g:int(_counts(g).argmax()))]:
        if name=='black' and not all((g==0).any() for g in grids):continue
        keep=_intersection((_global(g,func(g)) for g in grids),targets)
        for op in sorted(keep,key=lambda v:(len(v),v)):
            result=[dict(_global(g,func(g))).get(op) for g in grids[n:]]
            if all(y is not None for y in result):
                if len({t.shape for t in targets})==1 and len({g.shape for g in grids[:n]})>1:
                    if not all(y.shape==targets[0].shape for y in result):continue
                return name+'.'+op,result
    # Compare all consistent partitions. Alias identical grid parsings.
    allparts=[{k:(b,idx,total) for k,b,idx,total in partitions(g,same)} for g in grids]
    for d in allparts:
        for k,v in list(d.items()):
            if k.startswith('mode.') and v[0]==0:d['black.'+k.split('.')[1]]=v
    tried=set();weak=[]
    def priority(k):
        names=k.split('.')
        # If a color is a common background across demonstrations, favor consistent
        # masks over masks which change background on denser query grids.
        consistent=all(_counts(g)[0]==max(_counts(g)) for g in grids[:n])
        favor=(0 if names[0]=='black' and consistent else 1)
        return favor,(0 if names[-1].startswith('single') and not same else 1)
    for key in sorted(allparts[0],key=priority):
        if not all(key in d for d in allparts):continue
        parts=[d[key] for d in allparts]
        sig=tuple((b,k.tobytes()) for b,k,_ in parts)
        if sig in tried:continue
        tried.add(sig)
        if same:
            # Skip partitions with no relevant source pixels for any operation when possible.
            if any(num>40 for b,idx,num in parts):continue
        else:
            if any(g.size<t.size for g,t in zip(grids,targets)):continue
            valid=True
            for (bg,idx,total),t in zip(parts,targets):
                if not any(sorted((i.stop-i.start,j.stop-j.start)) in (sorted(t.shape),sorted((t.shape[0]+2,t.shape[1]+2)),sorted((2*t.shape[0],2*t.shape[1]))) for i,j in ndi.find_objects(idx)):
                    valid=False;break
            if not valid:
                if max(t.size for t in targets)>90 or max(p[-1] for p in parts)>35:continue
        args=[(g,b,i,*_objects(g,i,b)) for g,(b,i,_) in zip(grids,parts)]
        if same:
            labels=[a[2] for a in args];attr=[a[4] for a in args]
            for feat,lut in _recolor(grids,targets,labels,attr):
                if not all(all(o[feat] in lut for o in objs) for objs in attr[n:]):continue
                result=[_render(g,i,objs,feat,lut) for g,b,i,boxes,objs in args[n:]]
                weak.append((len(lut),key+'.recolor.'+feat,result))
                break
            for primitive in (_object_ops,_paint_masks):
                for k,out in _match_masks(primitive,args,grids,targets):
                    return key+'.paint.'+k,out
            keep=_intersection((_move(*a) for a in args),targets)
            for k in sorted(keep):
                result=[dict(_move(*a)).get(k) for a in args[n:]]
                if all(y is not None for y in result):return key+'.move.'+k,result
        else:
            if max(p[-1] for p in parts)<=35:
                keep=_intersection((_summaries(*a) for a in args),targets)
                for op in sorted(keep,key=lambda v:(len(v),v)):
                    result=[dict(_summaries(*a)).get(op) for a in args[n:]]
                    if all(y is not None for y in result):return key+'.'+op,result
            if not valid:continue
            options=[dict(_crop(*a,t.shape)) for a,t in zip(args,targets)]
            if any(not d for d in options):continue
            query=[dict(_crop(*a)) for a in args[n:]]
            tested=set()
            for k in options[0]:
                if not all(k in d for d in options+query):continue
                examples=[d[k] for d in options];proposed=[d[k] for d in query]
                sig2=tuple(_finger(x) for x in examples+proposed)
                if sig2 in tested:continue
                tested.add(sig2)
                if all(t.shape==(1,1) for t in targets) and any(y.shape!=(1,1) for y in proposed):continue
                if all(np.array_equal(y,t) for y,t in zip(examples,targets)):
                    return key+'.crop.'+k,proposed
                lut=_color_map(examples,targets)
                if lut is not None:
                    weak.append((np.count_nonzero(lut!=np.arange(10)),key+'.crop.recolor.'+k,[lut[y] for y in proposed]))
    if same and not weak:
        return _special(grids,targets)
    if weak:
        _,k,v=min(weak,key=lambda a:a[0])
        return k,v
    return None,None

def solve(train,queries):
    """Return a description and single prediction per query, or abstain."""
    if not train or not queries:return None,None
    grids=[np.asarray(row['input'],dtype=int) for row in train]+[np.asarray(g,dtype=int) for g in queries]
    targets=[np.asarray(row['output'],dtype=int) for row in train]
    key,out=_proposal(grids,targets)
    if out is None:return None,None
    return 'objects.'+key,[y.tolist() for y in out]
