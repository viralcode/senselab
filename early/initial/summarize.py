from pathlib import Path
import csv
import sys
import numpy as np

def summarize(folder):
    a=list(csv.DictReader((folder/'training.csv').open()))
    b=list(csv.DictReader((folder/'inference.csv').open()))
    seeds=sorted({int(x['seed']) for x in a})
    print(len(seeds),'worlds.',len(b)//6,'adaptation queries per model.')
    def col(rows,field):
        return np.array([float(r[field]) for r in rows])
    print('Training method       Training RMSE   Single RMSE   Pair RMSE   Within 0.20')
    errors={}
    for m in dict.fromkeys(r['mode'] for r in a):
        rows=[r for r in a if r['mode']==m]
        assert [int(r['seed']) for r in rows]==seeds
        errors[m]=col(rows,'test_rmse')
        print(f'{m:20s}',*[f'{col(rows,k).mean():12.5f}' for k in ('train_rmse','single_rmse','test_rmse','hit')])
    for a1,a2 in [('mutual','blocked'),('equal','six_shared'),('equal','mutual')]:
        diff = errors[a2]-errors[a1]
        ci=np.percentile(np.random.default_rng(1234).choice(diff,(5000,len(diff))).mean(axis=1),[2.5,97.5])
        print(a1,'versus',a2,'wins',int((diff>0).sum()),'mean paired RMSE reduction',round(diff.mean(),5),'bootstrap 95% interval',np.round(ci,5))
    print('Adaptation         Method            Mean error    Pooled RMSE   Spread   Recall RMSE   Within 0.20')
    for tr in ('mutual','equal'):
        for m in dict.fromkeys(r['mode'] for r in b):
            rows=[r for r in b if r['training']==tr and r['mode']==m]
            e=col(rows,'error')
            print(f'{tr:16s} {m:17s}', *[f'{k:11.5f}' for k in
                  [e.mean(),np.sqrt((e*e).mean()),col(rows,'spread').mean(),col(rows,'recall_rmse').mean(),np.mean(e<=.2)]])
            if m=='frozen':
                old=e
                spread=col(rows,'spread')
            if m=='consensus':
                both=(col(rows,'spread')<spread)&(e>old)
                print('Lower disagreement AND worse error:',int(both.sum()),'of',len(both))
if __name__=='__main__':summarize(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))

def followup(folder):
    if not (folder/'control.csv').exists():
        return
    c=list(csv.DictReader((folder/'control.csv').open()))
    d=list(csv.DictReader((folder/'constraint.csv').open()))
    print('Follow-up controls')
    for m in ('equal','equal_blocked'):
        r=[v for v in c if v['mode']==m]
        print(m,'test RMSE, hit',*[round(float(np.mean([float(v[k]) for v in r])),6) for k in ('test_rmse','hit')])
    for training in ('mutual','equal'):
        for mode in ('frozen','project','replay','constraint'):
            r=[v for v in d if v['mode']==mode and v['training']==training]
            errors=np.array([float(v['error']) for v in r])
            print(training,mode,'mean error, pooled RMSE, hit, recall RMSE',np.round(
                [errors.mean(),np.sqrt(np.mean(errors**2)),np.mean(errors<=.2),
                 np.mean([float(v['recall_rmse']) for v in r])],6))

if __name__=='__main__':followup(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
