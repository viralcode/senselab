"""One private link network per ambiguous scene. No class IDs or filenames in this API."""
import numpy as np
from scipy.sparse import csr_matrix
def soft(z):
    v=np.exp(z-z.max(axis=1,keepdims=True))
    return v/v.sum(axis=1,keepdims=True)
def neighbors(query,keys,leave_out=False):
    # The only edges are based on acoustics.
    z=query@keys.T
    if leave_out:np.fill_diagonal(z,-np.inf)
    k=min(32,len(keys)-int(leave_out))
    j=np.argpartition(-z,k-1,axis=1)[:,:k]
    r=np.arange(len(z))[:,None]
    rates=soft(z[r,j]/.06)
    return csr_matrix((rates.ravel(),j.ravel(),np.arange(0,(len(z)+1)*k,k)),shape=z.shape)
class Memory:
    def __init__(self,seed=43):
        self.seed=seed
        self.n=0
    def extend(self,features,proposals):
        n=len(features)
        assert n==len(proposals) and proposals.shape[1:]==(3,10)
        if not n:return
        rng=np.random.default_rng(self.seed+self.n)
        def append(name,t):
            setattr(self,name,np.concatenate([getattr(self,name),t]) if self.n else t.copy())
        append('x',features)
        append('q',proposals)
        append('W',rng.normal(size=(n,4,features.shape[1])))
        append('V',np.zeros((n,4,3)))
        self.n+=n
        self.A=neighbors(self.x,self.x,True)
        self.seen=1.-np.prod(1.-self.q,axis=1)
    def weights(self):
        h=np.tanh(np.einsum('nhd,nd->nh',self.W,self.x))
        return soft(np.einsum('nh,nhk->nk',h,self.V)),h
    def values(self):
        return (self.weights()[0][:,:,None]*self.q).sum(1)
    def loss_grad(self):
        # Each scene is explained only by other scenes. Backpropagation follows A.T.
        w,h=self.weights()
        p=(w[:,:,None]*self.q).sum(1)
        mass=np.sum((self.A@p)*self.seen,axis=1)+.001
        dp=-(self.A.T@(self.seen/mass[:,None]))
        dw=np.einsum('nkc,nc->nk',self.q,dp)
        dz=w*(dw-(w*dw).sum(1,keepdims=True))
        dv=h[:,:,None]*dz[:,None,:]
        dh=np.einsum('nhk,nk->nh',self.V,dz)*(1.-h*h)
        return -np.log(mass).sum(),(dh[:,:,None]*self.x[:,None,:],dv)
    def tune(self,steps=12):
        for i in range(steps):
            loss,(dw,dv)=self.loss_grad()
            for param,g in ((self.W,dw),(self.V,dv)):
                norm=np.linalg.norm(g,axis=(1,2),keepdims=True)
                param-=.45*g/np.maximum(norm,1.)
        return loss
    def predict(self,query):
        return neighbors(query,self.x)@self.values()
    def save(self,path):
        np.savez_compressed(path,x=self.x,q=self.q,W=self.W,V=self.V,seed=self.seed)
    @classmethod
    def load(cls,path):
        with np.load(path) as z:
            m=cls(int(z['seed']))
            m.extend(z['x'],z['q'])
            m.W=z['W']
            m.V=z['V']
            return m
