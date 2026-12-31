from pathlib import Path
import subprocess,ctypes as ct,json,csv
import numpy as np
data=Path('data')
a=np.load(data/'speech.npz')
y,split,speaker,digest,paths=[a[k] for k in ('y','split','spk','digest','paths')]
rng=np.random.default_rng(1027)
keep=[np.flatnonzero((split==k)&~np.isin(digest,digest[split>k])) for k in range(3)]
_,unique=np.unique(a["X"][keep[0]],axis=0,return_index=True)
keep[0]=keep[0][np.sort(unique)]
assert len(np.unique(a["X"],axis=0))==sum(len(np.unique(a["X"][k],axis=0)) for k in keep)
train=rng.permutation(keep[0]);n=len(train)
order=np.concatenate([train,*keep[1:]])
N=len(order)
x=np.ascontiguousarray(a['X'][order],dtype='<f8')
assert x.shape==(N,208) and np.allclose(np.linalg.norm(x,axis=1),1.)
if not Path('teacher.npz').exists():
    b=np.load('../linklab/cache/features.npz')
    np.savez_compressed('teacher.npz',labels=b['labels'],pool=b['pool'])
b=np.load('teacher.npz')
img=np.zeros(n,dtype=int)
for c in range(10):
    pos=np.where(y[train]==c)[0]
    img[pos]=rng.choice(np.flatnonzero(b['labels']==c),len(pos),replace=False)
targets=b['pool'][img].astype('<f8')
assert len(np.unique(img))==n and np.allclose(targets.sum(1),1)
targets.tofile(data/'targets')
x.tofile(data/'keys')
y[order].astype('u1').tofile(data/'y')
info=dict(train=n,validation=len(keep[1]),test=len(keep[2]),speakers=[len(set(speaker[p])) for p in keep],removed=len(y)-N,teacher_agrees=int(sum(targets.argmax(1)==y[train])))
print(info)
Path('split.json').write_text(json.dumps(info,indent=2))
with open('manifest.csv','w') as f:
    rows=csv.writer(f)
    rows.writerow(['id','file','split','speaker','sha256','digit','mnist_training_row'])
    for i,j in enumerate(order):
        rows.writerow([i,paths[j],['train','validation','test'][split[j]],speaker[j],digest[j],y[j],img[i] if i<n else ''])
subprocess.run(['g++','-shared','-fPIC','-O3','neighbors.cpp','-o','data/links.so'],check=True)
advance=ct.CDLL('./data/links.so').advance
advance.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
advance.restype=None
idx=np.full((N,6),-1,np.int32)
sc=np.full((N,6),-1e300)
plan=np.full((n,7,6),-1,np.int32)
for i in range(0,N,384):
    rows=x[i:i+384]@x[:n].T
    advance(n,i,len(rows),rows.ctypes.data,idx.ctypes.data,sc.ctypes.data,plan.ctypes.data)
    if i%3840==0:print('neighbors',i)
assert np.all((idx>=0)&(idx<n)) and np.all(plan<=np.arange(n)[:,None,None])
assert np.all(plan[:,0,0]==np.arange(n)) and np.all(idx[:n,0]==np.arange(n))
plan.tofile(data/'online')
idx.tofile(data/'final')
print('Graph ready.')
