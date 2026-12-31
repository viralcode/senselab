"""Unchanged Sense Lab internal and peer derivatives, extracted from SenseLab-Memory.zip graph.py."""
import numpy as np
def gradient(h,v,x,dv):
 # scalar output residual = v dot tanh(Wx)
 return ((dv[:,None]*v*(1-h*h))[:,:,None]*x[:,None,:],dv[:,None]*h)
def back(edges,alpha,labels,dlogit):
 # Adjoint of scatter-add in votes. An experience is updated by its peers too.
 return np.bincount(edges.ravel(),weights=(alpha*dlogit[np.arange(len(edges))[:,None],labels[edges]]).ravel(),minlength=len(labels)).astype('f')
