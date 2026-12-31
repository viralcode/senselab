import numpy as np
from train import gradient,forward,root,soft
from dataio import data
from classify import infer
r=np.random.default_rng(342)
p=r.normal(size=(24,4,58))
X=r.normal(size=(24,48))
y=r.integers(10,size=24)
idx=np.stack([np.roll(np.arange(24),i) for i in range(16)],axis=1)
order=np.argsort(idx.ravel(),kind='stable')
starts=np.r_[0,np.cumsum(np.bincount(idx.ravel()))]
for h in [2,4]:
    g=gradient(p,X,y,idx,h,order,starts)
    def loss(q):return -np.log(soft(forward(q,X,idx,h)[0].mean(1))[np.arange(24),y]).sum()
    for _ in range(10):
        v=r.normal(size=p.shape)*.01
        numeric=(loss(p+1.e-5*v)-loss(p-1.e-5*v))/2.e-5
        assert abs(numeric-(g*v[:,:h]).sum())<2.e-6
    y[0]=(y[0]+1)%10
    diff=gradient(p,X,y,idx,h,order,starts)-g
    assert np.array_equal(np.where(np.linalg.norm(diff,axis=(1,2))>0)[0],np.sort(idx[0]))
print('Directional differences and affected 16 neighbors verified.')
for task in ['mnist','fashion']:
    t=data(task)[2]
    z=soft(np.load(root/'results'/(task+'_peer11.npy')))
    for i in [0,5,125,260,5050]:
        np.testing.assert_allclose(z[i],infer(task,t[i]),atol=.0001)
    print('Checkpoint agrees on sample',task)
