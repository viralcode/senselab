import json, numpy as np, time
from pathlib import Path
split=json.load(open('results/split.json'))
known=[k for k,s in split.items() if s['train']]
novel=[k for k,s in split.items() if s['support']]
def features(k,part):
 return np.fromfile('cache/'+k+'.bin','<f4').reshape(1000,-1)[split[k][part]]
def loadset(keys,part):
 xs=[features(k,part) for k in keys]
 return np.concatenate(xs),np.repeat(np.arange(len(xs)),list(map(len,xs)))
def norm(x):
 return x/np.maximum(1e-6,np.linalg.norm(x,axis=1,keepdims=True))
def run(x,net):
 h=np.maximum(0,((x-net['mu'])/net['sd']).clip(-5,5)@net['w1']+net['b1'])
 z=np.maximum(0,h@net['w2']+net['b2'])
 return norm(z),z@net['w3']+net['b3']
def train():
 t0=time.time()
 rng=np.random.default_rng(848)
 x,y=loadset(known,'train')
 mu=x.mean(0,dtype='f8').astype('f');sd=x.std(0,dtype='f8').astype('f').clip(.04,None)
 x=((x-mu)/sd).clip(-5,5)
 def new(a,b):return [(rng.normal(size=(a,b))*np.sqrt(2/a)).astype('f'),np.zeros(b,'f')]
 params=new(x.shape[1],256)+new(256,96)+new(96,len(known))
 w,b,v,c,u,d=params
 m=[np.zeros_like(q) for q in params];s=[q.copy() for q in m]
 print('pairs',len(x),'parameters',sum(q.size for q in params))
 t=0
 for epoch in range(20):
  lr=.0025 if epoch<12 else .0008 if epoch<17 else .00025
  order=rng.permutation(len(x));acc=loss=0
  for i in range(0,len(x),1024):
   ix=order[i:i+1024];a=x[ix];target=y[ix];j=np.arange(len(a))
   h=np.maximum(a@w+b,0);z=np.maximum(h@v+c,0);p=z@u+d
   acc+=np.sum(p.argmax(1)==target)
   p-=p.max(1,keepdims=True);np.exp(p,out=p);p/=p.sum(1,keepdims=True)
   loss-=np.log(p[j,target]+1e-30).sum()
   p[j,target]-=1;p/=len(a)
   dz=(p@u.T)*(z>0);dh=(dz@v.T)*(h>0)
   t+=1
   for l,(q,g) in enumerate(zip(params,[a.T@dh,dh.sum(0),h.T@dz,dz.sum(0),z.T@p,p.sum(0)])):
    m[l]*=.9;m[l]+=.1*g;s[l]*=.999;s[l]+=.001*g*g
    q-=lr*(m[l]/(1-.9**t))/(np.sqrt(s[l]/(1-.999**t))+1e-8)
  print(epoch+1,round(float(loss/len(x)),6),round(float(acc/len(x)),6),round(time.time()-t0,2),flush=True)
  np.savez('model/encoder.npz',mu=mu,sd=sd,w1=w,b1=b,w2=v,b2=c,w3=u,b3=d,labels=known)
if __name__=='__main__':train()
