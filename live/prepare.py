from pathlib import Path
import sys,numpy as np, json
dest=Path(sys.argv[1])
cases=json.loads((dest/'cases.js').read_text().removeprefix("const cases=").removesuffix(';'))
with np.load('linklab/cache/features.npz') as d:
    X,y,s=d['X'],d['y'],d['s']
with np.load('linklab/cache/trials.npz') as d:
    ids,z=d['ids'],d['z']
t=np.array([int(row['sounds'][0][4:]) for row in cases])
exclude={int(v[4:]) for row in cases for v in row['sounds']}
test=[]
for sp in np.unique(s):
    for j in range(10):
        test.extend([k for k in np.flatnonzero((s==sp)&(y==j)) if k not in exclude][:2])
assert len(test)==120 and len(set(t))==60 and not set(test).intersection(exclude)
assert (ids[t]==[r['ids'] for r in cases]).all()
print('Image classifier correct on target',sum(z[t,[r['ans'] for r in cases]].argmax(1)==y[t]),'/60')
print('Speech similarities',np.percentile((X[test]@X[t].T).max(axis=1),[5,50,95]))
print('example',[(s[t[i]],y[t[i]],round(X[t[i]]@X[t[0]],3)) for i in range(12)])
features=dict(keys=X[t].round(6).tolist(),images=z[t].astype(float).round(7).tolist(),probes=X[test].round(6).tolist(),truth=y[test].tolist())
(dest/'features.js').write_text('const features='+json.dumps(features,separators=(',',':'))+';')
