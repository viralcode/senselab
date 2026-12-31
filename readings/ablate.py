"""Post-hoc test of between-work gradient sharing, with unchanged test routing."""
from model import *
def run():
 rows=data();group=np.array([p[0] for p in rows]);tr,te=split(group)
 op=[p[4] for p in rows];en=[p[5] for p in rows]
 tf=vec().fit([op[i] for i in tr]+[en[i] for i in tr])
 a=tf.transform(op);d=tf.transform(en)
 sv=TruncatedSVD(32,n_iter=5,random_state=78).fit(a[tr]+d[tr])
 z=normalize(sv.transform(a));y=normalize(sv.transform(d))
 x=normalize(np.column_stack([z[tr,:16],np.full(len(tr),.35,'f')]))
 ind,val=peers(a[tr],a[tr],True);ni,nv=peers(a[te],a[tr])
 c=choices(group[tr],901);f=features(a[tr],d[tr],z[tr],y[tr],c)
 ci=choices(group[te],411);fe=features(a[te],d[te],z[te],y[te],ci)
 audit=np.load('audit.npz');assert np.array_equal(te,audit['test']) and np.array_equal(te[ci],audit['choices'])
 truth=(ci==np.arange(len(te))[:,None]).argmax(1)
 same=group[tr][ind]==group[tr,None]
 # Redirect cross-work mass to self. Keep all within-work coefficients unchanged.
 g=graph(np.where(same,ind,np.arange(len(tr))[:,None]),val,len(tr),True,'linked')
 ranks={}
 for seed in (608,609,610):
  m=fit(x,y[tr],c,f,g,'linked',seed)
  prior=graph(ni,nv,len(tr),False,'linked')@embedding(m,x)
  s=score(fe,prior,y[te],ci,m)
  rank=(np.argsort(-s,axis=1,kind='stable')==truth[:,None]).argmax(1)+1
  ranks['within'+str(seed)]=rank
  print(seed,np.mean(rank==1),np.mean(rank<=5))
 np.savez_compressed('within.npz',**ranks)
if __name__=='__main__':run()
