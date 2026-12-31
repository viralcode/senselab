"""Input-matched shared classifier controls."""
import numpy as np, csv, sys
from train import root, soft, step
def train(X,y,T,width,seed):
    rng=np.random.default_rng(seed)
    dims=[(48,width),(1,width),(width,10),(1,10)] if width else [(48,10),(1,10)]
    p=[np.zeros(s,dtype='f') for s in dims]
    if width:
        p[0][:]=rng.normal(0,.25,p[0].shape)
    ms=[np.zeros_like(v) for v in p]
    vs=[np.zeros_like(v) for v in p]
    n=0
    for _ in range(36):
        ids=rng.permutation(len(X))
        for lo in range(0,len(X),256):
            n+=1
            sub=ids[lo:lo+256]
            x=X[sub]
            a=np.tanh(x@p[0]+p[1]) if width else x
            e=soft(a@p[-2]+p[-1])
            e[np.arange(len(x)),y[sub]]-=1
            e/=len(x)
            g=[a.T@e,e.sum(0,keepdims=True)]
            if width:
                b=(e@p[2].T)*(1-a*a)
                g=[x.T@b,b.sum(0,keepdims=True)]+g
            for v,m,u,d in zip(p,ms,vs,g):step(v,m,u,d,n,.003)
    return (np.tanh(T@p[0]+p[1]) if width else T)@p[-2]+p[-1]
def run(task):
    with np.load(root/'data'/(task+'_ready.npz')) as d:X,y,T,u,test=[d[k] for k in ('X','y','T','u','test')]
    out=root/'results'
    out.mkdir(exist_ok=True)
    rows=[]
    for k in [1,3,5,16]:
        z=np.eye(10)[y[test[:,:k]]].sum(1)
        rows.append([task,'knn'+str(k),0,(z.argmax(1)==u).mean()])
        np.save(out/(task+'_knn'+str(k)+'.npy'),z.astype('i'))
    for seed in [11,22,33]:
        for width,name in [(0,'linear'),(64,'shared')]:
            z=train(X,y,T,width,seed)
            rows.append([task,name,seed,(z.argmax(1)==u).mean()])
            print(rows[-1],flush=True)
            np.save(out/(task+'_'+name+str(seed)+'.npy'),z)
    with open(out/(task+'_baselines.csv'),'w') as f:
        w=csv.writer(f)
        w.writerow(['task','mode','seed','accuracy'])
        w.writerows(rows)
if __name__=='__main__':run(sys.argv[1])
