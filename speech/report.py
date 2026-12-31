import numpy as np,json,csv
from pathlib import Path
a=json.load(open('split.json'));n=a['train'];v=a['validation'];t=a['test']
truth=np.fromfile('data/y',dtype='u1')[n:]
rows=list(csv.DictReader(open('manifest.csv')))[n:]
spk=np.array([r['speaker'] for r in rows])
models=['small1','small2','vote','shared','episodes1','episodes2','direct1','direct2','beliefs1','beliefs2']
scores={k:np.fromfile('data/'+k+'.bin').reshape(-1,10) for k in models}
pred={k:p.argmax(1) for k,p in scores.items()}
metrics={}
for k,P in pred.items():
    correct=P==truth[:len(P)]
    stats=dict(validation=int(correct[:v].sum()),test=None)
    if len(P)==v+t:
        stats['test']=int(correct[v:].sum())
        stats['test_pct']=100*stats['test']/t
        stats['mean_speaker_pct']=100*float(np.mean([correct[v:][spk[v:]==s].mean() for s in set(spk[v:])]))
    print(k,stats)
    metrics[k]=stats
ids=np.unique(spk[v:],return_inverse=True)[1]
rng=np.random.default_rng(81)
bootstrap=rng.integers(0,max(ids)+1,(10000,max(ids)+1))
den=np.bincount(ids)[bootstrap].sum(1)
deltas={}
for k,P in pred.items():
    if len(P)<v+t or k=='beliefs2':continue
    diff=(pred['beliefs2'][v:]==truth[v:]).astype(float)-(P[v:]==truth[v:])
    bs=np.bincount(ids,weights=diff)[bootstrap].sum(1)/den
    deltas[k]=dict(points=diff.mean()*100,interval=np.percentile(100*bs,[2.5,97.5]).tolist(),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
    print('Full minus',k,deltas[k])
with open('predictions.csv','w') as f:
    out=csv.writer(f);out.writerow(['file','split','speaker','true_digit']+models+['score_'+str(k) for k in range(10)])
    for i,r in enumerate(rows):
        out.writerow([r['file'],r['split'],r['speaker'],truth[i]]+[p[i] if len(p)>i else '' for p in pred.values()]+list(scores['beliefs2'][i]))
cm=np.zeros((10,10),int)
np.add.at(cm,(truth[v:],pred['beliefs2'][v:]),1)
print(cm.diagonal(),cm.sum(1))
Path('metrics.json').write_text(json.dumps(dict(split=a,results=metrics,full_minus=deltas,test_confusion=cm.tolist()),indent=2))
