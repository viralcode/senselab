"""Search with a Bible reference or a new English phrase. Outputs come from the supplied trained weights."""
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
from learn import *
import sys
def search(query):
 v,x,z=matrices()
 if query in idx:
  i=idx[query];q=x[i];ctx=z[i];bk=book[i]
  print(query,txt[i])
 else:
  q=v.transform([query]);ctx=q;bk='query'
  if not q.nnz:raise ValueError('No indexed words in query')
  print(query)
 ids,F,_=featurize(x,z,q,ctx,np.array([bk]))
 m=dict(np.load('linked.npz'))
 scores=score(F,ids,m)[0]
 for pos,j in enumerate(np.argsort(-scores,kind='stable')[:5],1):
  u=ids[0,j];print(pos,ref[u],txt[u])
if __name__=='__main__':search(' '.join(sys.argv[1:]) or 'Luke.15.22')
