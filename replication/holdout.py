"""Fresh rotational worlds and an independent one-step output-head check."""
from factorial import *
from nonlinear import original_world

def run(seed):
    mutual.world=original_world
    p,data,(rot,held,T),cmd,net=fit(seed,'equal')
    rows=[]
    for k,pair in enumerate(held):
        x=T[0]
        act=np.zeros(N,dtype=bool)
        act[OWNER[np.isin(cmd,pair)]]=True
        answers={}
        for mask in [0,7,8,15]:
            a=[v.copy() for v in p]
            for _ in range(12):
                _,r=objective(a,data,net,N,'equal',selected=act)
                aux=grad(a,cmd,pair,x,mask)
                for i,use in enumerate([act,act[OWNER]]):
                    a[i][use]-=.14*(r[i][use]+aux[i][use]+.05*(a[i][use]-p[i][use]))
            answers[mask]=predict(a,cmd,pair,x)[0]
            if not mask:replay=a
        z=proposals(replay,cmd,pair[0],x)[0]
        y,(s,owners,live,_,h,dev)=proposals(replay,cmd,pair[1],z)
        # Direct head-only step for B at the replay point. No changes to z.
        step=np.einsum('nh,nd->nhd',h,dev)
        h2=np.sum(h*h,axis=-1)
        dy=-.14*np.mean(h2[:,None]*dev,axis=0)
        a=[v.copy() for v in replay]
        a[1][s]-=.14*step
        y2= predict(a,cmd,pair,x)[0]
        assert np.max(abs(y2-y-dy))<1e-10
        # Adjust only B, with the same update norm and equal functional rates.
        a=[v.copy() for v in replay]
        d=step/h2[:,None,None]
        scale=.14*np.linalg.norm(step)/np.linalg.norm(d)
        a[1][s]-=scale*d
        y3=predict(a,cmd,pair,x)[0]
        assert np.max(abs(y3-y))<1e-10
        target=mv(rot[pair[1]],mv(rot[pair[0]],x))
        rows.append(dict(seed=seed,pair=k,**{'c'+str(b):np.linalg.norm(u-target) for b,u in answers.items()},
             ordinary_error=np.linalg.norm(y2-target),ordinary_drift=np.linalg.norm(y2-y),
             normalized_drift=np.linalg.norm(y3-y),normalized_ratio=abs(1-scale),ordinary_ratio=np.linalg.norm((1-.14*h2[:,None])*dev-dy)/np.linalg.norm(dev)))
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=4)
    a.add_argument('--out',type=Path,default=Path('rerun'))
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        write_csv(args.out/'holdout.csv',[r for block in pool.map(run,range(200,250),chunksize=1) for r in block])
