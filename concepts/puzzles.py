"""One candidate per public ARC-AGI-1 evaluation task. No target grids in predictors."""
import numpy as np,json,zipfile,hashlib,subprocess
from pathlib import Path
from scipy.ndimage import label,find_objects
path=Path('data/arc.zip')
path.parent.mkdir(exist_ok=True)
if not path.exists():subprocess.run(['curl','-fsSL','https://codeload.github.com/fchollet/ARC-AGI/zip/refs/heads/master','-o',str(path)],check=True)
assert hashlib.sha256(path.read_bytes()).hexdigest()=='41d34778e944fe3a6e8192a6b3777d0c78818839b4fb6db98526f129781b2c58'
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
with zipfile.ZipFile(path) as z:
    tasks={Path(f).stem:json.loads(z.read(f)) for f in sorted(z.namelist()) if '/evaluation/' in f and f.endswith('.json')}
assert len(tasks)==400
inputs={k:dict(train=d['train'],queries=[i['input'] for i in d['test']]) for k,d in tasks.items()}
Path('data/queries.json').write_text(json.dumps(inputs))
subprocess.run(['node','cells.cjs'],check=True)
pred=json.load(open('data/predictions.json'))
results={}
for k,d in inputs.items():
    op,s=rule(d['train'],d['queries'])
    truth=[i['output'] for i in tasks[k]['test']]
    results[k]=dict(rule=op,symbolic=s==truth,neural=pred[k]==truth,combined=(s if op else pred[k])==truth,copy=d['queries']==truth)
print('candidates',sum(r['rule'] is not None for r in results.values()))
for name in ['neural','symbolic','combined','copy']:print(name,sum(r[name] for r in results.values()),len(results))
Path('puzzles.json').write_text(json.dumps(results,indent=1))
