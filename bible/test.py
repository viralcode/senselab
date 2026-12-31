from learn import *
def write(name,d):Path(name).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 data=dict(np.load('pairs.npz'))
 f=data['F'][N:];ids=data['ids'][N:]
 assert not np.any(ids>=N) and len(data['y'])==N
 scores={'words':f[:,:,0],'context':f[:,:,1]}
 for name in ['shared','local','linked']:
  m=dict(np.load(name+'.npz'))
  scores[name]=score(f,ids,m)
  assert np.isfinite(scores[name]).all()
 rankings={k:np.take_along_axis(ids,np.argsort(-a,axis=1,kind='stable'),axis=1) for k,a in scores.items()}
 # Predictions locked before reading Luke references.
 write('predictions.json',{ref[N+i]:{k:[ref[u] for u in a[i,:10]] for k,a in rankings.items()} for i in range(len(f))})
 gold=labels(True)
 print('test with at least one candidate',sum(bool(set(ids[k-N])&targets) for k,targets in gold.items()))
 metric={};hits={}
 for name,r in rankings.items():
  rank=np.array([next((l+1 for l,doc in enumerate(r[i-N]) if doc in targets),10000) for i,targets in gold.items()])
  metric[name]=[int(sum(rank<=u)) for u in (1,3,5,10)]
  hits[name]=(rank<=5).astype(int)
 print(metric)
 rng=np.random.default_rng(608)
 for method in ['words','context','shared','local']:
  diff=hits['linked']-hits[method]
  c=np.array([ch[i] for i in gold])
  num=np.array([diff[c==b].sum() for b in np.unique(c)])
  den=np.array([(c==b).sum() for b in np.unique(c)])
  ix=rng.integers(0,len(num),size=(10000,len(num)))
  print('top5 linked minus',method,'wins',int(sum(diff>0)),'losses',int(sum(diff<0)),'pp',100*diff.mean(),'chapter bootstrap',np.percentile(100*num[ix].sum(1)/den[ix].sum(1),[2.5,97.5]))
 for t in ['Luke.22.50','Luke.22.51','Luke.8.24','Luke.15.20','Luke.10.33','Luke.23.43','Luke.5.19','Luke.9.16','Luke.24.6','Luke.22.61']:
  i=idx[t]-N;print(t,[(k,[ref[u]+('*' if u in gold.get(i+N,set()) else '') for u in rankings[k][i,:5]]) for k in ['words','context','linked']])
 write('metrics.json',dict(n=len(gold),counts=metric))
 # Compact model and query features, with no lookup labels in the inference inputs.
 Path('web').mkdir(exist_ok=True)
 write('web/verses.json',rows)
 write('web/meta.json',dict(n=N,test=len(gold),counts=metric))
 write('web/grade.json',[sorted(gold.get(i,())) for i in range(N,M)])
 ids.astype('<u2').tofile('web/ids.bin')
 f.astype('<f4').tofile('web/features.bin')
 # Net outputs are frozen, but the browser evaluates the local nets too.
 m['edges'].astype('<u2').tofile('web/edges.bin')
 np.concatenate([m[k].ravel() for k in ['mu','sd','A','b','c','x','W','V']]).astype('<f4').tofile('web/net.bin')
