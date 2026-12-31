"""Check archived outcomes without downloading the corpus or fitting again."""
import csv,json
import numpy as np
from predict import load,encode,run
a=json.load(open('metrics.json'))
rows=list(csv.DictReader(open('predictions.csv')))
manifest=list(csv.DictReader(open('manifest.csv')))
for field in ['speaker','sha256']:
    groups=[set(r[field] for r in manifest if r['split']==s) for s in ['train','validation','test']]
    assert not (groups[0]&groups[1] or groups[1]&groups[2] or groups[0]&groups[2])
assert len(manifest)==sum(a['split'][k] for k in ('train','validation','test'))
test=[r for r in rows if r['split']=='test']
assert len(test)==a['split']['test']
for k,m in a['results'].items():
    if m['test'] is None:continue
    correct=sum(r[k]==r['true_digit'] for r in test)
    assert m['test']==correct
    print(k,correct,len(test),round(100*correct/len(test),3))
clips=json.load(open('web/model/clips.json'))
pred=run(load('speech-model.npz'),np.stack([encode(f'web/model/{i}.wav') for i in range(len(clips))]))
for c,p in zip(clips,pred):
    r=test[c['row']]
    assert r['file']==c['file'] and int(r['beliefs2'])==p.argmax()
    assert abs(p-np.array([float(r['score_'+str(i)]) for i in range(10)])).max()<1.e-5
print('All sample predictions reproduced from raw WAV.')
