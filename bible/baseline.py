"""Additional whole-index BM25 control, with documents and questions as single verses."""
from corpus import *
from sklearn.feature_extraction.text import CountVectorizer
v=CountVectorizer(stop_words=vectorizer().stop_words,dtype=np.float32)
a=v.fit_transform(txt[:N]).tocsr();q=v.transform(txt[N:]).tocsr()
q.data[:]=1
df=np.bincount(a.indices,minlength=a.shape[1])
idf=np.log((N+1)/(df+.5))
length=a.sum(1).A1
norm=1.2*(.25+.75*length/length.mean())
a.data[:]=idf[a.indices]*a.data*2.2/(a.data+np.repeat(norm,np.diff(a.indptr)))
rankings=[]
for start in range(0,M-N,128):
 s=(q[start:start+128]@a.T).toarray()
 rankings.extend(np.argsort(-s,kind='stable')[:,:10])
gold=labels(True)
counts=[sum(bool(set(rankings[i-N][:k])&t) for i,t in gold.items()) for k in [1,3,5,10]]
print('Full BM25 control',counts)
for t in ['Luke.18.3','Luke.22.33','Luke.22.50','Luke.15.22']:
 print(t,[ref[j] for j in rankings[idx[t]-N]])
Path('bm25.json').write_text(json.dumps({ref[i+N]:[ref[j] for j in row] for i,row in enumerate(rankings)}))
