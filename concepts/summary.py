import json,numpy as np
from pathlib import Path
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
a=json.load(open('trials.json'));s=json.load(open('speech.json'))
y=np.fromfile('data/y.bin',dtype='u1')
cluster=[]
for r,t in zip(s,a['trials']):
    g=np.zeros(250,int)
    for j,ix in enumerate(r['clusters']):g[ix]=j
    u=y[t['unlabeled']]
    cluster.append([len(r['clusters']),adjusted_rand_score(u,g),normalized_mutual_info_score(u,g)])
total=len(a['test']);results={}
for k in ['1','5','20','50']:
    results[k]={}
    for method in ('net','nearest','vote'):
        v=np.array([z['metric'][k][method]/total for z in s])
        results[k][method]=[v.mean(),v.std(),v.min(),v.max()]
print(total,a['speakers'],np.mean(cluster,0),results)
Path('acoustic-summary.json').write_text(json.dumps(dict(clusters=cluster,tests=total,speakers=a['speakers'],accuracy=results),indent=2))
