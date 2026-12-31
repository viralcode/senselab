"""Check finite differences through connected passage networks."""
import numpy as np
from model import graph,embedding
from sense_grad import gradient
rng=np.random.default_rng(84)
n=6
inds=np.array([[(i+j)%n for j in range(1,6)] for i in range(n)])
G=graph(inds,np.ones((n,5),'f'),n,True,'linked').astype(float)
m={'W':rng.normal(size=(n,4,17)),'V':rng.normal(size=(n,4,32))}
x=rng.normal(size=(n,17));c=rng.normal(size=32)
def value():return (G@embedding(m,x))[0]@c
p=np.zeros((n,32));p[0]=c
d=G.T@p
h=np.tanh(np.einsum('ijk,ik->ij',m['W'],x))
dw=gradient(h,np.einsum('ijk,ik->ij',m['V'],d),x,np.ones(n))[0]
dv=h[:,:,None]*d[:,None,:]
for key,grad in [('W',dw),('V',dv)]:
 for i in [0,1]:
  u=np.zeros_like(grad);u[i]=rng.normal(size=u[i].shape)
  original=m[key];m[key]=original+1e-6*u;a=value()
  m[key]=original-1e-6*u;b=value();m[key]=original
  num=(a-b)/2e-6;est=(u*grad).sum()
  assert abs(est)>1e-7 and abs(est-num)<1e-6
  print(key,('owner','neighbor')[i],abs(est-num))
