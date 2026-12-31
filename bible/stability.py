from learn import *
import multiprocessing as mp
if __name__=='__main__':
 data=dict(np.load('pairs.npz'))
 code=np.load('linked.npz')['x']
 def fit_one(spec):
  seed,mode=spec
  m=train(data,mode,code,seed)
  values=score(data['F'][N:],data['ids'][N:],m)
  return spec,np.take_along_axis(data['ids'][N:],np.argsort(-values,axis=1,kind='stable')[:,:5],axis=1)
 with mp.get_context('fork').Pool(4) as p:
  raw=p.map(fit_one,[(s,m) for s in (609,610,611,612) for m in ('shared','local','linked')])
 gold=labels(True)
 for (seed,mode),rr in raw:
  print('rerun',seed,mode,*[sum(bool(set(rr[i-N,:k])&t) for i,t in gold.items()) for k in [1,5]])
