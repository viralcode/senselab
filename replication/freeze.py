"""Literal parameter freezes, with the same freeze applied to the control.
Also test the leave-one-path-out gradients with stepwise matching of auxiliary norms."""
from factorial import *
def run(seed):
    p,data,(rot,held,T),cmd,net=model(seed)
    rows=[]
    for k,pair in enumerate(held):
        active=np.zeros(N,dtype=bool)
        active[OWNER[np.isin(cmd,pair)]]=True
        x=T[0]
        norms=[]
        for name in ['none','A','B','H','normA','normB','normH','normS']:
            for weight in ([1] if name.startswith('norm') else [0,1]):
                q=[v.copy() for v in p]
                flags=[active.copy(),active[OWNER].copy()]
                if name=='H':flags[0][:]=False
                if name=='A':flags[1][cmd==pair[0]]=False
                if name=='B':flags[1][cmd==pair[1]]=False
                code=15 if not name.startswith('norm') else 15-2**'ABHS'.index(name[-1])
                for s in range(ADAPT_STEPS):
                    _,g=objective(q,data,net,N,mode='equal',selected=active)
                    if weight:
                        aux=grad(q,cmd,pair,x,code)
                        length=np.sqrt(sum((w*w).sum() for w in aux))
                        if name=='none':norms.append(length)
                        scale=norms[s]/length if name.startswith('norm') else 1.
                        for i in (0,1):g[i]+=scale*aux[i]
                    for i,use in enumerate(flags):
                        q[i][use]-=ADAPT_LR*(g[i][use]+ANCHOR*(q[i][use]-p[i][use]))
                for i,use in enumerate(flags):assert np.array_equal(q[i][~use],p[i][~use])
                y,sd=predict(q,cmd,pair,x)
                target=mv(rot[pair[1]],mv(rot[pair[0]],x))
                rows.append(dict(seed=seed,pair=k,name=name,weight=weight,error=np.linalg.norm(y-target),spread=np.sqrt(sd)))
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=4)
    a.add_argument('--out',type=Path,default=Path('rerun'))
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        write_csv(args.out/'freeze.csv',[r for block in pool.map(run,range(100,150),chunksize=1) for r in block])
