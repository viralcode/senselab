"""One proposed solution, selected from candidate outputs without access to targets."""
import json
from pathlib import Path
import sys
def read(name):return json.loads(Path('data/'+name+'.json').read_text())
def select(split):
    tasks=read(split);nets=read(split+'-nets');trees=read(split+'-trees')
    rules=read(split+'-rules');router=read(split+'-router');old=read(split+'-old')
    result={}
    for k in tasks:
        pred={'old':old[k]};d={}
        for outputs in (nets,trees,rules):
            pred.update(outputs[k]['pred']);d.update(outputs[k]['details'])
        meta=d['neural']
        exact=next((name for name in ('prior','geometry','objects') if name in pred),None)
        # When all observed contexts fit and every query context has a trained memory,
        # a lookup is possible. Otherwise consult the learned across-task selector.
        covered=meta['fit']==1 and meta['coverage']==1
        tree='relations' if 'relations' in pred else None
        s=router[k]['networkScore'] if k in router else None
        default='neural' if covered or not tree else tree
        learned='neural' if not tree or s>=.5 else tree
        pick=exact or ('neural' if covered else learned)
        methods=dict(baseline='prior' if 'prior' in pred else 'old',symbolic=exact,
            fixed=exact or default,router_only=exact or learned,combined=pick,
            no_neural=exact or ('weighted' if covered or not tree else tree),
            rules_trees=exact or tree,rules_neural=exact or 'neural')
        result[k]=dict(choices=methods,details=d,router=router.get(k),pred=pred)
    Path('data/'+split+'-final.json').write_text(json.dumps(result,separators=(',',':')))
if __name__=='__main__':
    for split in sys.argv[1:]:select(split)
