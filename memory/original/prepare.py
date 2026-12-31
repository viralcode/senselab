"""Materialize public challenge inputs separately from answer files."""
from pathlib import Path
import subprocess,zipfile,hashlib,json
def datasets():
    path=Path('data');path.mkdir(exist_ok=True)
    specs=[('arc','fchollet/ARC-AGI','master','41d34778e944fe3a6e8192a6b3777d0c78818839b4fb6db98526f129781b2c58'),('arc2','arcprize/ARC-AGI-2','main','270f2ef8adafa0d0df099a9335d6ff27f25838de75af3ce778e4c872228b9958')]
    for slug,repo,branch,digest in specs:
        p=path/(slug+'.zip')
        if not p.exists():subprocess.run(['curl','--retry','2','-fsSL','https://codeload.github.com/'+repo+'/zip/refs/heads/'+branch,'-o',str(p)],check=True)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,slug+' source archive changed'
        for part in (['training','evaluation'] if slug=='arc' else ['evaluation']):
            name='dev' if part=='training' else slug
            with zipfile.ZipFile(p) as z:
                tasks={Path(f).stem:json.loads(z.read(f)) for f in sorted(z.namelist()) if '/'+part+'/' in f and f.endswith('.json')}
            assert len(tasks)==(120 if name=='arc2' else 400)
            stripped={k:dict(train=d['train'],queries=[i['input'] for i in d['test']]) for k,d in tasks.items()}
            labels={k:[i['output'] for i in d['test']] for k,d in tasks.items()}
            (path/(name+'.json')).write_text(json.dumps(stripped))
            (path/(name+'-targets.json')).write_text(json.dumps(labels))
            yield name,stripped
if __name__=='__main__':
    sets=dict(datasets());seen=set();ids=set()
    for name,tasks in sets.items():
        sig={hashlib.sha256(json.dumps(v,sort_keys=True).encode()).digest() for v in tasks.values()}
        print(name,len(tasks),'previously seen IDs',len(set(tasks)&ids),'identical input tasks',len(sig&seen))
        ids.update(tasks);seen.update(sig)
    withheld={json.dumps(v['train'],sort_keys=True) for name in ['arc','arc2'] for v in sets[name].values()}
    excluded=sorted(k for k,v in sets['dev'].items() if json.dumps(v['train'],sort_keys=True) in withheld)
    Path('data/excluded-dev.json').write_text(json.dumps(excluded))
    print('Router will exclude',len(excluded),'development puzzles.')
