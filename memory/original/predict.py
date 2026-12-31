"""Run all experts on a new puzzle using only demonstration outputs and query inputs."""
import json,sys,tempfile,shutil,os,subprocess
from pathlib import Path
import solve,choose

def predict(t):
    train=t['train']
    qs=t['queries'] if 'queries' in t else [row['input'] for row in t['test']]
    if not 1<=len(train)<=12 or not 1<=len(qs)<=12:raise ValueError('Supply 1 to 12 examples and 1 to 12 queries')
    task=dict(train=[{'input':r['input'],'output':r['output']} for r in train],queries=qs)
    for g in qs+[x[k] for x in train for k in ['input','output']]:
        if not (1<=len(g)<=30 and 1<=len(g[0])<=30 and all(len(row)==len(g[0]) and all(type(c)==int and 0<=c<=9 for c in row) for row in g)):raise ValueError('Use rectangular grids with colors 0 through 9')
    workdir=Path.cwd()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            for f in ['neural.cjs','route.cjs','growing.js']:
                shutil.copy(workdir/f,dest/f)
            (dest/'data').mkdir()
            for tag in ['dev','dev-nets','dev-trees','dev-targets','excluded-dev']:
                shutil.copy(workdir/'data'/(tag+'.json'),dest/'data')
            os.chdir(dest)
            solve.init(['neural','prior','geometry','objects','relations'])
            try:
                _,out=solve.solve(('new',task))
            finally:
                solve.node.stdin.close();solve.node.wait(timeout=30)
            def file(tag,r):Path('data/custom'+tag+'.json').write_text(json.dumps({'new':r}))
            file('',task)
            for tag,methods in [('-nets',['neural','nearest','weighted','prior']),('-trees',['relations']),('-rules',['geometry','objects'])]:
                file(tag,{k:{m:v for m,v in vals.items() if m in methods} for k,vals in out.items()})
            # The historical baseline field is not used for any new prediction.
            file('-old',None)
            subprocess.run(['node','route.cjs','custom'],stdout=sys.stderr,check=True)
            choose.select('custom')
            r=choose.read('custom-final')['new'];p=r['pred'];selected=r['choices']['combined']
            return dict(selected=selected,prediction=p[selected],neural=p['neural'],weighted=p['weighted'],details=r['details'],router=r['router'])
    finally:os.chdir(workdir)
if __name__=='__main__':
    t=json.loads(Path(sys.argv[1]).read_text());os.chdir(Path(__file__).resolve().parent)
    print(json.dumps(predict(t)))
