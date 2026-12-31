import zipfile,re,json,collections,numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from pathlib import Path
BOOKS="Gen Exod Lev Num Deut Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr Ezra Neh Esth Job Ps Prov Eccl Song Isa Jer Lam Ezek Dan Hos Joel Amos Obad Jonah Mic Nah Hab Zeph Hag Zech Mal Matt Mark Luke John Acts Rom 1Cor 2Cor Gal Eph Phil Col 1Thess 2Thess 1Tim 2Tim Titus Phlm Heb Jas 1Pet 2Pet 1John 2John 3John Jude Rev".split()
lines=zipfile.ZipFile('bible.zip').read('engwebp_vpl.txt').decode().splitlines()
codes=dict(zip(dict.fromkeys(x.split()[0] for x in lines),BOOKS,strict=True))
def parse(x):
 b,n,t=x.split(' ',2);return codes[b]+'.'+n.replace(':','.'),t.strip()
rows=[parse(r) for r in lines if parse(r)[1]]
rows.sort(key=lambda r:r[0].startswith('Luke.'))
ref,txt=zip(*rows);idx={r:i for i,r in enumerate(ref)}
N=next(i for i,t in enumerate(ref) if t.startswith('Luke.'));M=len(rows)
book=np.array([r.split('.')[0] for r in ref]);ch=np.array([r.rsplit('.',1)[0] for r in ref])
def labels(test):
 out=collections.defaultdict(set);records=0
 for line in zipfile.ZipFile('links.zip').read('cross_references.txt').decode().splitlines()[1:]:
  a,span,w=line.split('\t')[:3]
  if a not in idx or int(w)<=0:continue
  i=idx[a]
  if (i>=N)!=test:continue
  b,_,c=span.partition('-')
  if b not in idx or (c and c not in idx):continue
  j=idx[b];end=idx[c] if c else j
  if j>=N or end>=N or book[j]!=book[end] or book[i]==book[j] or end-j>29 or end<j:continue
  records+=1;out[i].update(range(j,end+1))
 print('test' if test else 'train','directed records',records,'pairs',sum(map(len,out.values())),'queries',len(out),flush=True)
 return out
def vectorizer():
 return TfidfVectorizer(stop_words=sorted(set(ENGLISH_STOP_WORDS)-set('not never no nothing all few alone one first last'.split())),sublinear_tf=True,ngram_range=(1,2),min_df=2,dtype=np.float32,max_df=.15)
def matrices():
 v=vectorizer().fit(txt[:N]);x=v.transform(txt)
 ii=[];jj=[];a=[]
 for i in range(M):
  for d,w in zip(range(-2,3),[.4,.7,1.,.7,.4]):
   if 0<=i+d<M and ch[i]==ch[i+d]:ii.append(i);jj.append(i+d);a.append(w)
 c=sparse.csr_matrix((np.array(a,'f'),(ii,jj)),shape=(M,M))
 return v,x,normalize(c@x).tocsr()
K=64
def best(s,k):
 ix=np.argpartition(s,-k,axis=1)[:,-k:]
 return np.take_along_axis(ix,np.argsort(-np.take_along_axis(s,ix,axis=1),axis=1),axis=1)
def featurize(x,z,q,qz,bks,peer=False):
 # No label information enters candidate generation at test time.
 a=(q@x[:N].T).toarray();b=(qz@z[:N].T).toarray()
 score=np.maximum(a,b)
 same=np.equal(bks[:,None],book[:N][None,:])
 links=None
 if peer:
  links=best(.55*a+.45*b,6)
 score[same]=-1
 # Retain both relevant lexical and contextual results.
 aa=a.copy();aa[same]=-1
 i=best(aa,16);np.put_along_axis(score,i,2.,axis=1);ids=best(score,K)
 def gather(t):return np.take_along_axis(t,ids,axis=1)
 u,w=gather(a),gather(b)
 e=gather((q@z[:N].T).toarray());f=gather((qz@x[:N].T).toarray())
 # Contrast current verse with its four neighbors.
 feats=np.stack([u,w,e,f,np.sqrt(u),np.sqrt(w),np.maximum(e-u,0),np.maximum(f-u,0),u*w,
  (u>0).astype('f'),(w>0).astype('f'),np.broadcast_to(np.sqrt(q.getnnz(1)[:,None])/6,u.shape),np.sqrt(x.getnnz(1)[ids])/6],axis=2)
 return ids.astype('i'),feats.astype('f'),links
if __name__=='__main__':
 print('nonempty',M,'training',N,'held out',M-N)
 gold=labels(False)
 v,x,z=matrices()
 print('vocabulary',len(v.vocabulary_))
 import multiprocessing as mp
 def block(span):
  i,end=span;sl=slice(i,end)
  ids,F,L=featurize(x,z,x[sl],z[sl],book[sl],i<N)
  y=np.array([[int(j) in gold.get(r,()) for j in row] for r,row in enumerate(ids,i)],dtype='f') if i<N else None
  return ids,F,L,y
 spans=[(i,min(i+96,end)) for start,end in [(0,N),(N,M)] for i in range(start,end,96)]
 parts=[]
 with mp.get_context('fork').Pool(4) as pool:
  for r in pool.imap(block,spans):
   parts.append(r)
   if len(parts)%50==0:print('blocks',len(parts),len(spans))
 ids,F,peers,y=[np.concatenate([r[j] for r in parts if r[j] is not None]) for j in range(4)]
 peers=np.array([[i]+[j for j in a if j!=i][:5] for i,a in enumerate(peers)],dtype='i')
 assert (ids<N).all() and (peers<N).all() and len(ids)==M and len(y)==N
 print('candidate positives',np.sum(y),'queries with a hit',sum(y.sum(1)>0))
 np.savez('pairs.npz',ids=ids,F=F,y=y,peers=peers)
