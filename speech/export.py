import numpy as np,json,sys
from pathlib import Path
from predict import run,load
a=json.load(open('split.json'));n=a['train']
X=np.fromfile('data/keys').reshape(-1,208)
read=lambda name:np.fromfile('data/'+name+'.bin')
Z=read('Z').reshape(n,10);B=read('B').reshape(10,4,209);C=read('C').reshape(10,4)
W=read('W').reshape(n,4,208);V=read('V').reshape(n,4,10)
z=np.einsum('ij,ijk->ik',np.tanh(np.einsum('ijk,ik->ij',W,X[:n])),V)
assert np.max(abs(z-Z))<1e-10
parts=dict(K=X[:n],Z=Z,B=B,C=C)
np.savez_compressed('speech-model.npz',**{k:v.astype('<f4') for k,v in parts.items()})
m=load('speech-model.npz')
Y=X[n:];p=np.vstack([run(m,Y[i:i+128]) for i in range(0,len(Y),128)])
ref=read('beliefs2').reshape(-1,10)
print('export verification',len(p),'class differences',sum(p.argmax(1)!=ref.argmax(1)),'max score difference',abs(p-ref).max())
assert np.array_equal(p.argmax(1),ref.argmax(1))
if len(sys.argv)>1:
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    for i,v in enumerate(np.array_split(m[0],4)):v.astype('<f4').tofile(out/f'keys{i}.bin')
    for k in ('Z','B','C'):parts[k].astype('<f4').tofile(out/f'{k}.bin')
np.savez('weights.npz',**parts,W=W,V=V,targets=np.fromfile('data/targets').reshape(n,10),counts=np.array(json.load(open('data/bcounts.json'))))
