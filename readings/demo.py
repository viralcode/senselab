"""Pack held-out queries and the small subset of seed 608 weights they require."""
import json,numpy as np
from pathlib import Path
rows=json.load(open('passages.json'))
a=np.load('examples.npz');audit=np.load('audit.npz')
def fmt(x):return np.round(x.astype(float),7).tolist()
def part(i):
 k,src,l,r,_,_=rows[i]
 return f'{k} · {src} · {l}–{r}'
def build():
 out={'items':[], 'names':{k:n.split(' •')[0] for k,n,*_ in json.load(open('sources.json'))}}
 out['names']['maha']='Mahabharata'
 for i,q in enumerate(a['query']):
  ids=a['options'][i];key=np.flatnonzero(ids==q).item()
  item={'source':part(q),'book':rows[q][0],'prompt':rows[q][4],'options':[rows[j][5] for j in ids],'truth':key,'rank':int(audit['linked608'][a['sample'][i]]),'peers':[part(j) for j in a['neighbors'][i]]}
  for k in ['weights','x','W','V','y','f']:item[k]=fmt(a[k][i])
  out['items'].append(item)
 for k in ['A','b','r','mu','sd']:out[k]=fmt(a[k])
 html=Path('demo.template').read_text().replace('PACKED_DATA',json.dumps(out,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
 Path('index.html').write_text(html)
if __name__=='__main__':build()
