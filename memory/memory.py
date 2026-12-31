import sys,json,subprocess
from pathlib import Path
import numpy as np
from graph import keys,fit,retrieve,weights,votes,pools
from train import norm
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'ref'))
import verifiers
def extract(pairs):
 return np.array(json.loads(subprocess.check_output(['node','-e',"""const f=require('./features');console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8')).map(f)))"""],cwd=root,input=json.dumps(pairs).encode())),'f')
class Library:
 def __init__(self):
  self.net=dict(np.load(root/'model/encoder.npz'))
  self.labels=list(self.net['labels'])
  self.m=dict(np.load(root/'model/experiences.npz'))
  self.lookup=pools(self.m['group'],len(self.m['anchors']))
 def score(self,x):
  m=self.m;k,base=keys(x,self.net)
  e,s=retrieve(k,m['k'],(k@m['anchors'].T).argmax(1),self.lookup)
  a=weights(s);n=len(self.labels)
  vote=votes(e,a,m['y'],n);graph=votes(e,a,m['y'],n,m['value'])
  return dict(encoder=base,vote=vote,graph=graph,combined=base+graph)
def remember(x,y,labels,net):
 k,_=keys(x,net,True);e,s=retrieve(k,k)
 return dict(labels=np.array(labels),**fit(k,y,len(labels),e,s))
def recall(x,m,net):
 k,_=keys(x,net,True);e,s=retrieve(k,m['k'])
 a=weights(s);n=len(m['labels'])
 return dict(vote=votes(e,a,m['y'],n),graph=votes(e,a,m['y'],n,m['value']))
def verify(task,candidates):
 # Programs are hand-written by Michael Hodel. Reject any mismatch, no query target needed.
 def grid(g):return tuple(map(tuple,g))
 for key in candidates:
  fn=getattr(verifiers,'verify_'+key,None)
  if fn is None:continue
  try:
   if not all(fn(grid(q['input']))==grid(q['output']) for q in task['train']):continue
   pred=[[list(r) for r in fn(grid(g))] for g in task['queries']]
   if all(0<len(g)<=30 and 0<len(g[0])<=30 and all(len(row)==len(g[0]) and all(type(c) is int and 0<=c<=9 for c in row) for row in g) for g in pred):return key,pred
  except (RuntimeError,ArithmeticError,TypeError,IndexError,ValueError,KeyError,StopIteration,AttributeError,AssertionError):continue
 return None,None
def rank(scores,labels,count=5):
 return [str(labels[i]) for i in np.argsort(-scores,kind='stable')[:count] if scores[i]>0]
