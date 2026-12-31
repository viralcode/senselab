"""Listwise learning of a verse ranker, with and without connected verse memories."""
from corpus import *
from sense_grad import gradient,back
def forward(x,W,V,width=4):
 h=np.tanh(np.einsum('ijk,ik->ij',W,x));h[:,width:]=0
 return h,(h*V).sum(1)
def train(data,mode,x,seed=608):
 rng=np.random.default_rng(seed)
 ok=np.flatnonzero(data['y'].sum(1)>0)
 f=data['F'][ok];ids=data['ids'][ok];y=data['y'][ok];y/=y.sum(1,keepdims=True)
 mu=f.mean(axis=(0,1),dtype=np.float64).astype('f');sd=f.std(axis=(0,1),dtype=np.float64).astype('f').clip(.025,None)
 f=((f-mu)/sd).clip(-5,5)
 W=rng.normal(0,.6,(N,4,9)).astype('f');V=np.zeros((N,4),'f')
 edges=data['peers'];labels=np.zeros(N,'i')
 alpha=np.tile(np.array([.55]+[.09]*5 if mode=='linked' else [1]+[0]*5,'f'),(N,1))
 A=rng.normal(0,.27,(f.shape[-1],24)).astype('f');b=np.zeros(24,'f');c=rng.normal(0,.2,24).astype('f')
 m=[np.zeros_like(g) for g in [A,b,c]];v=[g.copy() for g in m];t=0
 for epoch in range(14):
  h,value=forward(x,W,V,2 if epoch==0 else 4)
  prior=(alpha*value[edges]).sum(1)
  ds=np.zeros(N,'f');loss=0
  order=rng.permutation(len(ok))
  for i in range(0,len(ok),384):
   ix=order[i:i+384];xx=f[ix].reshape(-1,len(mu));zz=np.maximum(xx@A+b,0)
   scores=(zz@c).reshape(-1,K)+prior[ids[ix]]
   p=np.exp(scores-scores.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
   loss-=np.sum(y[ix]*np.log(p+1e-12))
   delta=(p-y[ix]).ravel()
   ds+=np.bincount(ids[ix].ravel(),weights=delta,minlength=N)
   delta/=len(ix);dz=delta[:,None]*c*(zz>0)
   t+=1
   for j,(param,g) in enumerate(zip([A,b,c],[xx.T@dz,dz.sum(0),zz.T@delta])):
    m[j]*=.9;m[j]+=.1*g;v[j]*=.999;v[j]+=.001*g*g
    param-=(.005 if epoch<10 else .001)*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
  if mode!='shared':
   d=back(edges,alpha,labels,ds[:,None])
   dw,dv=gradient(h,V,x,d.clip(-2,2))
   W-=.11*(dw+.02*W);V-=.11*(dv+.02*V)
  if epoch in [0,4,9,13]:print(mode,epoch+1,loss/len(ok),flush=True)
 _,value=forward(x,W,V)
 return dict(mu=mu,sd=sd,A=A,b=b,c=c,edges=edges,alpha=alpha,W=W,V=V,x=x,value=value,prior=(alpha*value[edges]).sum(1))
def score(f,ids,m):
 h=np.maximum(((f-m['mu'])/m['sd']).clip(-5,5)@m['A']+m['b'],0)
 return h@m['c']+m['prior'][ids]
if __name__=='__main__':
 import multiprocessing as mp
 data=dict(np.load('pairs.npz'))
 v,x,z=matrices()
 proj=np.random.default_rng(61).normal(size=(x.shape[1],8)).astype('f')
 code=normalize(np.c_[x[:N]@proj,np.ones(N,'f')])
 def fit(mode):
  net=train(data,mode,code);np.savez(mode+'.npz',**net)
 with mp.get_context('fork').Pool(3) as p:p.map(fit,['shared','local','linked'])
