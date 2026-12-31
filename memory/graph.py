"""A local neural net for each experience. Routing uses frozen embeddings.
The loss of each lesson differentiates into every network on its retrieved edges.
"""
import numpy as np
from train import norm,run
def keys(x,net,blend=False):
 z,s=run(x,net)
 if blend:
  raw=norm(((x-net['mu'])/net['sd']).clip(-5,5))
  z=norm(np.c_[z,raw])
 return z,s
def nearest(q,k,m=6):
 s=q@k.T
 # Repeated row maxima avoid a second large integer matrix.
 rows=np.arange(len(q))
 sel=[];sims=[]
 for _ in range(min(m,len(k))):
  idx=s.argmax(1);sel.append(idx);sims.append(s[rows,idx]);s[rows,idx]=-10
 return np.array(sel).T,np.array(sims).T
def retrieve(q,k,groups=None,lookup=None):
 if groups is None:
  return nearest(q,k)
 order=np.argsort(groups)
 cuts=np.r_[0,np.flatnonzero(np.diff(groups[order]))+1,len(groups)]
 ids=np.empty((len(q),6),np.int32);sim=np.empty_like(ids,dtype='f')
 for a,b in zip(cuts[:-1],cuts[1:]):
  group=order[a:b];pool=lookup[groups[group[0]]]
  for i in range(0,len(group),512):
   ix=group[i:i+512];idx,sim[ix]=nearest(q[ix],k[pool]);ids[ix]=pool[idx]
 return ids,sim
def weights(sim):
 e=np.exp((sim-sim.max(1,keepdims=True))/.045)
 return e/e.sum(1,keepdims=True)
def votes(idx,alpha,y,nclass,value=None):
 out=np.zeros((len(idx),nclass),'f')
 v=alpha if value is None else alpha*value[idx]
 np.add.at(out,(np.arange(len(idx))[:,None],y[idx]),v)
 return out
def gradient(h,v,x,dv):
 # scalar output residual = v dot tanh(Wx)
 return ((dv[:,None]*v*(1-h*h))[:,:,None]*x[:,None,:],dv[:,None]*h)
def back(edges,alpha,labels,dlogit):
 # Adjoint of scatter-add in votes. An experience is updated by its peers too.
 return np.bincount(edges.ravel(),weights=(alpha*dlogit[np.arange(len(edges))[:,None],labels[edges]]).ravel(),minlength=len(labels)).astype('f')
def fit(k,y,classes,edges,sim,epochs=10):
 rng=np.random.default_rng(177)
 projection=rng.normal(size=(k.shape[1],8)).astype('f')
 x=norm(np.c_[k@projection,np.ones(len(k),'f')])
 w=rng.normal(0,.6,size=(len(k),4,x.shape[1])).astype('f')
 v=np.zeros((len(k),4),'f')
 alpha=weights(sim)
 for epoch in range(epochs):
  width=2 if epoch==0 else 4
  h=np.tanh(np.einsum('ijk,ik->ij',w,x));h[:,width:]=0
  value=2+(h*v).sum(1)
  # Full-batch gradient accumulated in chunks.
  dv=np.zeros(len(y),'f');loss=0.
  for i in range(0,len(y),8192):
   sl=slice(i,i+8192);e=edges[sl];a=alpha[sl]
   s=votes(e,a,y,classes,value)
   p=np.exp(s-s.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
   ix=np.arange(len(s)),y[sl]
   loss-=float(np.log(p[ix]+1.e-20).sum());p[ix]-=1
   dv+=back(e,a,y,p)
  if epoch in (0,epochs-1):print('graph step',epoch+1,'loss',loss/len(y),'width',width,flush=True)
  dw,dv=gradient(h,v,x,dv.clip(-2,2))
  w-=.45*dw;v-=.45*dv
 h=np.tanh(np.einsum('ijk,ik->ij',w,x))
 return dict(w=w,v=v,projection=projection,value=2+(h*v).sum(1),k=k,y=y)
def pools(group,n):
 return [np.flatnonzero(group==i) if (group==i).sum()>=6 else np.arange(len(group)) for i in range(n)]
if __name__=='__main__':
 from train import loadset,known
 x,y=loadset(known,'train');net=dict(np.load('model/encoder.npz'))
 k,s=keys(x,net);del s;anchors=k[np.random.default_rng(751).choice(len(k),192,replace=False)];group=(k@anchors.T).argmax(1)
 ix,sim=retrieve(k,k,group,pools(group,len(anchors)))
 print('training',len(y),'networks,',int((ix!=np.arange(len(y))[:,None]).sum()),'peer links')
 mem=fit(k,y,len(known),ix,sim)
 np.savez('model/experiences.npz',anchors=anchors,group=group,edges=ix,**mem)
