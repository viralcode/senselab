import json,numpy as np
from pathlib import Path
r=json.load(open('retrieval.json'));a=json.load(open('reading.json'))
assert len(r)==499 and len(a)==120 and len(set((x['index'],x['method']) for x in a))==120
assert all(x['s']>=7 for x in r)
for m in ['graph','tfidf','no_edges']:
    for subset in [r,[x for x in r if len(x['gold'])>1]]:
        print(m,'any,all,total',sum(bool(set(x['gold'])&set(x[m])) for x in subset),sum(set(x['gold'])<=set(x[m]) for x in subset),len(subset))
for m in ['graph','tfidf']:
    sub=[x for x in a if x['method']==m]
    print(m,'exact',sum(x['exact'] for x in sub),len(sub),'F1',np.mean([x['f1'] for x in sub]))
a=json.load(open('acoustic-summary.json'))
print('Mean count, ARI, NMI',np.mean(a['clusters'],0))
for shots,item in a['accuracy'].items():print(shots, {k:round(v[0]*100,2) for k,v in item.items()})
