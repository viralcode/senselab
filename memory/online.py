"""Teach a rule name or recognize a new puzzle from demonstrations alone.
Labels with a matching RE-ARC program may yield a grid prediction.
"""
import argparse,json,subprocess,os,sys,tempfile
from pathlib import Path
import numpy as np
from memory import extract,Library,remember,recall,verify,rank,root
def check(g):
 return isinstance(g,list) and 1<=len(g)<=30 and all(isinstance(r,list) and 1<=len(r)==len(g[0])<=30 and all(type(v)==int and 0<=v<=9 for v in r) for r in g)
def read(path):
 obj=json.loads(path.read_text());p=obj['train']
 qs=obj.get('queries',[]) or [r['input'] for r in obj.get('test',[])]
 if not (1<=len(p)<=1000 and all(check(r['input']) and check(r['output']) for r in p) and all(check(g) for g in qs)):raise ValueError('Invalid demonstration or query')
 return dict(train=[{'input':r['input'],'output':r['output']} for r in p],queries=qs)
def commit(file,data):
 file.parent.mkdir(exist_ok=True,parents=True)
 with tempfile.NamedTemporaryFile(dir=file.parent,delete=False) as f:np.savez_compressed(f,**data)
 os.replace(f.name,file)
def teach(file,t,label):
 if not label.strip() or len(label)>80:raise ValueError('Use a short rule name')
 v=extract(t['train'])
 ids=[json.dumps(r['input'],separators=(',',':')) for r in t['train']]
 bank={}
 if file.exists():
  old=dict(np.load(file));bank={uid:(x,str(old['labels'][y])) for uid,x,y in zip(old['ids'],old['raw'],old['y'])}
 for uid,x in zip(ids,v):bank[uid]=(x,label)
 if len(bank)>3000:raise ValueError('Use a separate notebook after 3,000 inputs')
 x=np.stack([v[0] for v in bank.values()]);labels=sorted({v[1] for v in bank.values()})
 y=np.array([labels.index(v[1]) for v in bank.values()])
 m=remember(x,y,labels,dict(np.load(root/'model/encoder.npz')))
 commit(file,dict(ids=list(bank),raw=x,**m))
 return {'inputs':len(x),'labels':labels}
def solve(t,bank=None):
 x=extract(t['train'])
 lib=Library();sc=lib.score(x)
 known=rank(sc['encoder'].sum(0),lib.labels)
 graph=rank(sc['combined'].sum(0),lib.labels)
 user=[]
 if bank and bank.exists():
  m=dict(np.load(bank));user=rank(recall(x,m,lib.net)['graph'].sum(0),m['labels'])
 candidates=list(dict.fromkeys(user+graph))
 key,p=verify(t,candidates) if t['queries'] else (None,None)
 if t['queries']:
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'input.json';path.write_text(json.dumps(t))
   res=json.loads(subprocess.check_output([sys.executable,str(root/'original/predict.py'),str(path)]))
   if p is None or res['selected'] in ('prior','geometry','objects'):
    key='previous solver / '+res['selected'];p=res['prediction']
 return dict(personal=user,encoder=known,linked=graph,executed=key,grids=p)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('task',type=Path);a.add_argument('--teach');a.add_argument('--bank',type=Path,default=Path('personal.npz'))
 args=a.parse_args();t=read(args.task)
 print(json.dumps(teach(args.bank,t,args.teach) if args.teach else solve(t,args.bank),indent=2))
