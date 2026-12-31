"""Compute squared endpoint errors and the diversity identity at the final stage."""
from factorial import *
from experiment import widths

def run(seed):
    p,data,(rot,held,T),cmd,net=model(seed)
    rows=[]
    for k,(a,b) in enumerate(held):
        active=np.isin(np.arange(N),OWNER[np.isin(cmd,[a,b])])
        for j,x in enumerate(T[:4]):
            target=rot[b]@(rot[a]@x)
            for code in [0,15]:
                q=[v.copy() for v in p]
                for _ in range(ADAPT_STEPS):
                    _,g=objective(q,data,net,N,'equal',selected=active)
                    _,_,aux=agreement(q,cmd,(a,b),x)
                    for i,use in enumerate([active,active[OWNER]]):
                        q[i][use]-=ADAPT_LR*(g[i][use]+(code==15)*aux[i][use]+ANCHOR*(q[i][use]-p[i][use]))
                # Loop over members separately, without calling predict() or proposals().
                u=x
                for c in (a,b):
                    preds=[]
                    for s in np.flatnonzero(cmd==c):
                        i=OWNER[s]
                        w=widths(N,'full')[i]
                        preds.append(u+q[1][s,:w].T@np.tanh(q[0][i,:w]@u))
                    u=np.mean(preds,axis=0)
                member=np.mean([np.sum((f-target)**2) for f in preds])
                diversity=np.mean([np.sum((f-u)**2) for f in preds])
                mse=np.sum((u-target)**2)
                assert abs(member-diversity-mse)<1e-12
                rows.append(dict(seed=seed,pair=k,query=j,code=code,member=member,diversity=diversity,mse=mse))
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--jobs',type=int,default=4)
    a.add_argument('--out',type=Path,default=Path('rerun'))
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with mp.Pool(args.jobs) as pool:
        write_csv(args.out/'ambiguity.csv',[r for block in pool.map(run,range(100,150),chunksize=1) for r in block])
