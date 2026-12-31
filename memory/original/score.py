"""Separate exact grader. Nothing here is imported by the predictors."""
from choose import read
import numpy as np,json,csv
from pathlib import Path
from scipy.stats import binomtest
results=Path('results');results.mkdir(exist_ok=True)
modes=['old','prior','baseline','neural','nearest','weighted','geometry','objects','symbolic','relations','rules_trees','rules_neural','no_neural','fixed','router_only','combined']
summary={}
for split in ['arc','arc2']:
    inp=read(split);answers=read(split+'-targets');res=read(split+'-final')
    assert len(res)==len(inp)==len(answers)
    r=[];selections={};sub={}
    excluded=set(read('arc')) if split=='arc2' else set()
    if split=='arc':
        seen={json.dumps(v['train'],sort_keys=True) for v in read('dev').values()}
        excluded={k for k,v in inp.items() if json.dumps(v['train'],sort_keys=True) in seen}
    for k,x in res.items():
        pred=x['pred'];need=answers[k];primary=x['choices']['combined']
        row={'id':k,'overlap':int(k in excluded),'selected':primary}
        for m in modes:
            p=pred.get(x['choices'].get(m,m))
            row[m]=int(p==need)
        row['same_size']=int(all(np.shape(u['input'])==np.shape(u['output']) for u in inp[k]['train']))
        row['solved_by_any_expert']=int(any(a==need for a in pred.values()))
        r.append(row)
        selections[k]=pred[primary]
        assert len(pred[primary])==len(need)
    for dataset,rows in [('all',r),('disjoint',[t for t in r if not t['overlap']])]:
        def total(k):return sum(t[k] for t in rows)
        d={'n':len(rows),'solved':{k:total(k) for k in modes},'selection':{},'paired':{}}
        for source in sorted({t['selected'] for t in rows}):
            tr=[t for t in rows if t['selected']==source]
            d['selection'][source]=[sum(t['combined'] for t in tr),len(tr)]
        for a,b in [('combined','baseline'),('neural','old'),('neural','weighted'),('combined','no_neural'),('combined','fixed')]:
            wins=sum(t[a]>t[b] for t in rows)
            lost=sum(t[a]<t[b] for t in rows)
            d['paired'][a+'-'+b]=[wins,lost,binomtest(wins,lost+wins,.5).pvalue if wins+lost else 1]
        print(split,dataset,d['n'],d['solved'])
        if dataset=='all':print(d['selection'],d['paired'])
        sub[dataset]=d
    summary[split]=sub
    (results/(split+'-submission.json')).write_text(json.dumps(selections))
    with open(results/(split+'-audit.csv'),'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(r[0]));wr.writeheader();wr.writerows(r)
(results/'summary.json').write_text(json.dumps(summary,indent=2))
