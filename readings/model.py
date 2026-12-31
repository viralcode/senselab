"""Sense Lab continuation retrieval. Each opening owns a small growing network."""
import json,time,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sense_grad import gradient
F=np.float32
K=16
def data():
 return json.loads(Path('passages.json').read_text())
def vec():
 return TfidfVectorizer(min_df=3,max_df=.1,strip_accents='unicode',sublinear_tf=True,dtype=F,stop_words=sorted(ENGLISH_STOP_WORDS.union('thou thy thee ye hath shalt unto thine thee doth didst art thee verily thee dost said say shall'.split())))
def split(group):
 rng=np.random.default_rng(542)
 held=np.zeros(len(group),bool)
 for k in np.unique(group):
  ix=np.flatnonzero(group==k)
  blocks=np.array_split(ix,max(5,len(ix)//10))
  for j in rng.permutation(len(blocks))[:max(2,round(len(blocks)/5))]:held[blocks[j]]=True
 return np.flatnonzero(~held),np.flatnonzero(held)
def choices(group,seed):
 rng=np.random.default_rng(seed)
 c=np.zeros((len(group),K),np.int32)
 for k in np.unique(group):
  ix=np.flatnonzero(group==k)
  assert len(ix)>=K,(k,len(ix))
  for i in ix:
   v=rng.choice(len(ix)-1,K-1,replace=False)
   j=np.searchsorted(ix,i)
   c[i]=rng.permutation(np.r_[i,ix[v+(v>=j)]])
 return c
def peers(a,b,train=False):
 # TF-IDF neighbors of each opening. No candidate or ending enters routing.
 ids=np.zeros((a.shape[0],5),np.int32);strength=np.zeros(ids.shape,'f')
 bt=b.T.tocsr()
 for i in range(0,a.shape[0],128):
  s=(a[i:i+128]@bt).tocsr()
  for j in range(s.shape[0]):
   off=slice(s.indptr[j],s.indptr[j+1]);v=s.data[off];ind=s.indices[off]
   allow=ind!=i+j if train else np.ones(len(v),bool)
   t=np.flatnonzero(allow)
   if len(t)>5:t=t[np.argpartition(-v[t],4)[:5]]
   t=t[np.argsort(-v[t],kind='stable')]
   ids[i+j,:len(t)]=ind[t];strength[i+j,:len(t)]=v[t]
 return ids,strength
def graph(ind,val,n,train,mode):
 val=val.copy();ind=ind.copy()
 if mode=='isolated' and not train:val[:,1:]=0
 w=val/(val.sum(1,keepdims=True)+1e-15)
 i=np.arange(len(ind))
 if train:
  rate=.55 if mode=='linked' else 0.
  w*=rate
  ind=np.column_stack([i,ind]);w=np.column_stack([1-w.sum(1),w])
 return csr_matrix((w.ravel(),(i.repeat(w.shape[1]),ind.ravel())),shape=(len(i),n),dtype=F)
def features(q,d,z,y,c):
 out=np.zeros((*c.shape,5),'f')
 for j,ix in enumerate(c.T):
  top=q.multiply(d[ix]).tocsr()
  out[:,j,0]=np.asarray(top.sum(1)).ravel()
  out[:,j,1]=np.diff(top.indptr)
  out[:,j,2]=top.max(axis=1).toarray().ravel()
  out[:,j,3]=(z*y[ix]).sum(1)
  out[:,j,4]=np.log1p(np.diff(d.indptr)[ix])
 return out
def fit(x,y,c,f,mat,mode,seed,epochs=9):
 # Four hidden units emit a vector, so each candidate gets a different residual.
 rng=np.random.default_rng(seed);n=len(x)
 W=rng.normal(0,.45,(n,4,x.shape[1])).astype(F);V=np.zeros((n,4,y.shape[1]),'f')
 A=rng.normal(0,.32,(5,20)).astype(F);b=np.zeros(20,'f');r=rng.normal(0,.25,20).astype(F)
 mu=f.mean((0,1),dtype='d').astype(F);sd=f.std((0,1),dtype='d').astype(F).clip(.01)
 f=((f-mu)/sd).clip(-6,6)
 m=[np.zeros_like(t) for t in (A,b,r)];v=[t.copy() for t in m];t=0
 target=(c==np.arange(n)[:,None]).astype(F)
 for e in range(epochs):
  h=np.tanh(np.einsum('ijk,ik->ij',W,x))
  if e==0:h[:,2:]=0
  pred=mat@np.einsum('ij,ijk->ik',h,V)
  dp=np.zeros_like(pred);loss=0.;order=rng.permutation(n)
  for i in range(0,n,512):
   sl=order[i:i+512];inp=f[sl].reshape(-1,5)
   hidden=np.maximum(inp@A+b,0)
   dest=y[c[sl]]
   score=(hidden@r).reshape(-1,K)+np.einsum('ij,ikj->ik',pred[sl],dest)
   p=np.exp(score-score.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
   loss-=float(np.sum(target[sl]*np.log(p+1e-12)))
   err=p-target[sl]
   dp[sl]=np.einsum('ik,ikj->ij',err,dest)
   u=err.ravel()/len(sl);dz=u[:,None]*r*(hidden>0);t+=1
   for j,(par,g) in enumerate(zip([A,b,r],[inp.T@dz,dz.sum(0),hidden.T@u])):
    m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
    par-=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
  if mode!='shared':
   d=mat.T@dp
   # Original scalar-output Sense Lab gradient, contracted with output vector gradient.
   dh=np.einsum('ijk,ik->ij',V,d)
   dw,_=gradient(h,dh,x,np.ones(n,'f'))
   dv=h[:,:,None]*d[:,None,:]
   if e==0:dw[:,2:]=0
   W-=.17*(dw+.01*W);V-=.17*(dv+.01*V)
  if e in (0,epochs-1):print(seed,mode,e+1,round(loss/n,5),flush=True)
 return dict(W=W,V=V,A=A,b=b,r=r,mu=mu,sd=sd)
def embedding(model,x):
 h=np.tanh(np.einsum('ijk,ik->ij',model['W'],x))
 return np.einsum('ij,ijk->ik',h,model['V'])
def score(f,prior,y,c,m):
 s=np.maximum(((f-m['mu'])/m['sd']).clip(-6,6)@m['A']+m['b'],0)@m['r']
 return s+np.einsum('ij,ikj->ik',prior,y[c])
def main(full=False):
 rows=data();group=np.array([p[0] for p in rows]);tr,te=split(group)
 if full:tr=np.arange(len(group))
 print('training',len(tr),'full',full,flush=True)
 op=[p[4] for p in rows];en=[p[5] for p in rows]
 tf=vec().fit([op[i] for i in tr]+[en[i] for i in tr])
 a=tf.transform(op);d=tf.transform(en)
 sv=TruncatedSVD(32,n_iter=5,random_state=78).fit(a[tr]+d[tr])
 z=normalize(sv.transform(a));y=normalize(sv.transform(d))
 x=normalize(np.column_stack([z[tr,:16],np.full(len(tr),.35,'f')]))
 print('lexicon',a.shape[1],flush=True)
 ind,val=peers(a[tr],a[tr],True)
 edges=(group[tr][ind]!=group[tr,None])&(val>0)
 print('cross work links',int(edges.sum()),'of',int((val>0).sum()),flush=True)
 c=choices(group[tr],901);f=features(a[tr],d[tr],z[tr],y[tr],c)
 print('features ready',flush=True)
 if not full:
  ci=choices(group[te],411);fe=features(a[te],d[te],z[te],y[te],ci)
  ni,nv=peers(a[te],a[tr])
  truth=(ci==np.arange(len(te))[:,None]).argmax(1)
  ranks={}
  def test(label,s):
   order=np.argsort(-s,axis=1,kind='stable')
   rank=(order==truth[:,None]).argmax(1)+1
   ranks[label]=rank
   print(label,'top1',np.mean(rank==1),'top5',np.mean(rank<=5),flush=True)
  test('tfidf',fe[:,:,0]);test('lsa',fe[:,:,3])
 for seed in ([608] if full else [608,609,610]):
  for mode in (['linked'] if full else ['shared','isolated','linked']):
   g=graph(ind,val,len(tr),True,mode)
   model=fit(x,y[tr],c,f,g,mode,seed)
   if full:
    np.savez_compressed('linked.npz',**model,x=x,components=sv.components_,terms=np.array(tf.get_feature_names_out(),dtype=str),idf=tf.idf_,ind=ind,val=val)
   else:
    vecs=embedding(model,x)
    if seed==608 and mode=="linked":
     sample=np.concatenate([np.random.default_rng(73).choice(np.flatnonzero(group[te]==k),min(6,int(sum(group[te]==k))),replace=False) for k in dict.fromkeys(group)])
     ii=ni[sample]
     np.savez_compressed('examples.npz',sample=sample,query=te[sample],options=te[ci[sample]],neighbors=tr[ii],weights=nv[sample],W=model['W'][ii],V=model['V'][ii],x=x[ii],f=fe[sample],y=y[te[ci[sample]]],**{k:model[k] for k in ['mu','sd','A','b','r']})
    for router in (['isolated','linked'] if mode=='isolated' else ['linked']):
     prior=graph(ni,nv,len(tr),False,router)@vecs
     test((mode if mode!='isolated' or router=='isolated' else 'pool')+str(seed),score(fe,prior,y[te],ci,model))
 if not full:
  np.savez_compressed('audit.npz',test=te,choices=te[ci],**ranks)
  summary={}
  for k in ['ALL']+list(dict.fromkeys(group)):
   mask=(group[te]==k) if k!='ALL' else np.ones(len(te),bool)
   summary[str(k)]={'n':int(mask.sum()),'train':int(len(tr) if k=='ALL' else (group[tr]==k).sum())}
   for name in ['tfidf','lsa','shared','isolated','pool','linked']:
    vals=np.array([r[mask] for label,r in ranks.items() if label.startswith(name)])
    summary[str(k)][name]=[round(float(np.mean(vals<=cut)),6) for cut in [1,5]]
  Path('metrics.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main('--full' in sys.argv)
