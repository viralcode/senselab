import json,zipfile,numpy as np
from train import loadset,known,novel,split,norm
from memory import Library,remember,recall,verify,rank,extract
from pathlib import Path
from multiprocessing import Pool
def measure(scores,y):
 return {name:int((s.argmax(1)==y).sum()) for name,s in scores.items()}
def cases(k):
 with zipfile.ZipFile('ref/re_arc.zip') as z:
  items=json.loads(z.read('re_arc/tasks/'+k+'.json'))
 return [items[i] for i in split[k]['test']]
def trial(args):
 k,plans=args
 rows=cases(k);out=[]
 for i in range(30):
  a,b,q=rows[3*i:3*i+3]
  task=dict(train=[a,b],queries=[q['input']])
  row={};cache={}
  for name,candidates in plans.items():
   seq=tuple(candidates[i])
   key,p=None,None
   for candidate in seq:
    if candidate not in cache:cache[candidate]=verify(task,[candidate])
    key,p=cache[candidate]
    if key:break
   row[name]=[key,p==[q['output']]]
  out.append(row)
 return k,out
def evaluate(labels,scores,prefix):
 plans={}
 for name,s in scores.items():
  sums=s.reshape(len(labels)*30,3,-1)[:,:2].sum(1)
  for count in (1,5):
   plans[name+str(count)]=[rank(row,labels,count) for row in sums]
 jobs=[(k,{m:seq[i*30:i*30+30] for m,seq in plans.items()}) for i,k in enumerate(labels)]
 with Pool(6) as p:rows=dict(p.imap(trial,jobs))
 Path('results/'+prefix+'-queries.json').write_text(json.dumps(rows))
 return {m:sum(q[m][1] for items in rows.values() for q in items) for m in plans}
def public(lib,name):
 read=lambda s:json.load(open('original/data/'+name+s+'.json'))
 tasks=read('');old=read('-final')
 x=extract([p for t in tasks.values() for p in t['train']]);sc=lib.score(x)
 pos=0;out={}
 for k,t in tasks.items():
  a=old[k];choice=a['choices']['combined'];prior=a['pred'][choice]
  j=pos+len(t['train']);row={'old':prior}
  for method in ('encoder','combined'):
   ids=rank(sc[method][pos:j].sum(0),lib.labels)
   program,guess=verify(t,ids)
   row[method+'Rule']=program
   row[method]=prior if a['choices']['symbolic'] or guess is None else guess
  pos=j;out[k]=row
 Path('results/'+name+'-predictions.json').write_text(json.dumps(out))
 gold=read('-targets')
 return {m:[k for k,r in out.items() if r[m]==gold[k]] for m in ('old','encoder','combined')}
if __name__=='__main__':
 lib=Library();net=lib.net
 x,y=loadset(known,'test');sc=lib.score(x)
 result={'known':measure(sc,y)}
 result['known']['n']=len(y)
 print(result)
 result['knownQueries']=evaluate(known,sc,'known');print(result['knownQueries'])
 x,y=loadset(novel,'test');tr,ty=loadset(novel,'support');learn={}
 raw=lambda xx:norm(((xx-net['mu'])/net['sd']).clip(-5,5))
 scores={}
 for count in (1,5,20):
  mask=np.arange(len(tr))%20<count
  m=remember(tr[mask],ty[mask],novel,net)
  np.savez('model/few'+str(count)+'.npz',**m)
  m=dict(np.load('model/few'+str(count)+'.npz'))
  q=recall(x,m,net)
  q['rawPrototype']=raw(x)@norm(raw(tr[mask]).reshape(50,count,-1).mean(1)).T
  learn[count]=measure(q,y);print(count,learn[count])
  for name in ('graph','vote'):scores[name+'_'+str(count)+'shot_']=q[name]
 result['novel']=learn
 result['novelQueries']=evaluate(novel,scores,'novel')
 print(result['novelQueries'])
 for name in ('arc','arc2'):
  hit=public(lib,name)
  result[name]={m:len(h) for m,h in hit.items()}
  result[name]['gained']=sorted(set(hit['combined'])-set(hit['old']))
  result[name]['lost']=sorted(set(hit['old'])-set(hit['combined']))
  print(name,result[name])
 Path('results/report.json').write_text(json.dumps(result,indent=2))
