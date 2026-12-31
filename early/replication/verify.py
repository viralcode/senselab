"""Differentiate the downstream disagreement in state space and with fixed inputs."""
import numpy as np
from mutual import fit, proposals, agreement
from pathway import state_gradient,intervene
p,data,(_,pairs,T),cmd,_=fit(100,'equal')
pair=pairs[0]
x=T[0]
z,dz,_=state_gradient(p,cmd,pair,x)
def penalty(p,action,state):
    return .5*np.sum(proposals(p,cmd,action,state)[1][-1]**2)
def fixed(p):
    return penalty(p,pair[0],x)+penalty(p,pair[1],z)
u=1e-5
numerical=np.array([(penalty(p,pair[1],z+u*d)-penalty(p,pair[1],z-u*d))/(2*u) for d in np.eye(3)])
print('State derivative discrepancy',np.max(abs(numerical-dz)))
assert np.allclose(numerical,dz,atol=1e-7,rtol=0)
vec=intervene(p,cmd,pair,x,True)
rng=np.random.default_rng(23)
errors=[]
for i in range(30):
    v=[rng.normal(size=a.shape) for a in p]
    v=[a/np.linalg.norm(a) for a in v]
    a=fixed([w+u*d for w,d in zip(p,v)])
    b=fixed([w-u*d for w,d in zip(p,v)])
    errors.append(abs((a-b)/(2*u)-sum(np.sum(g*d) for g,d in zip(vec,v))))
print('Fixed state discrepancy',max(errors))
assert max(errors)<1e-7
