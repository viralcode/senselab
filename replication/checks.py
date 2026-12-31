"""Check implementations against gradients, stored results and independent score identities."""
from factorial import *
def check():
    p,data,(R,held,T),cmd,net=model(100)
    x,pair=T[0],held[0]
    _,_,g=agreement(p,cmd,pair,x)
    allg=grad(p,cmd,pair,x,15)
    for layer in (0,1):
        assert np.allclose(g[layer],allg[layer],atol=1e-12,rtol=0)
        assert np.allclose(sum(grad(p,cmd,pair,x,k)[layer] for k in (1,2,4,8)),allg[layer])
    rr=np.random.default_rng(35)
    def penalty(c,point,q):
        return .5*np.sum(proposals(q,cmd,c,point)[1][-1]**2)
    z=proposals(p,cmd,pair[0],x)[0]
    def isolate(q,code):
        if code==8:
            new_z=proposals(q,cmd,pair[0],x)[0]
            return penalty(pair[1],new_z,p)
        r=[q[0],p[1]] if code==4 else [p[0],q[1]]
        return (penalty(pair[0],x,r) if code&5 else 0)+(penalty(pair[1],z,r) if code&6 else 0)
    for code in [1,2,4,8]:
        diffs=[]
        for _ in range(30):
            vec=[rr.normal(size=a.shape) for a in p[:2]]
            vec=[v/np.linalg.norm(v) for v in vec]
            def test(u):
                return isolate([a+u*v for a,v in zip(p,vec)],code)
            est=(test(1.e-5)-test(-1.e-5))/2.e-5
            exact=sum((v*w).sum() for v,w in zip(grad(p,cmd,pair,x,code),vec))
            diffs.append(abs(est-exact))
        print('path',code,'max derivative discrepancy',max(diffs))
        assert max(diffs)<1e-7
    print('Pass.')
if __name__=='__main__':check()
