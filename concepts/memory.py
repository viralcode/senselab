"""Speaker-aware turn graph. No gold QA labels in the retrieval features."""
import numpy as np,json,torch,re
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path

def flatten(conv):
    turns=[]
    for key in conv:
        if re.fullmatch('session_[0-9]+',key):
            for row in conv[key]:
                turns.append(dict(id=row['dia_id'],session=key,date=conv[key+'_date_time'],speaker=row['speaker'],text=row['text']))
    return turns

def features(turns,questions):
    texts=[t['text'] for t in turns]
    qs=[s.lower() for s in questions]
    names=[r['speaker'].lower() for r in turns]
    def sim(**kwargs):
        vec=TfidfVectorizer(sublinear_tf=True,**kwargs)
        try: corpus=vec.fit_transform(texts)
        except ValueError:return np.zeros((len(qs),len(names)))
        return (vec.transform(qs)@corpus.T).toarray()
    w=sim(stop_words='english')
    c=sim(analyzer='char_wb',ngram_range=(3,5))
    b=sim(ngram_range=(1,2))
    tagged=np.array([[name in q for name in names] for q in qs],float)
    const=lambda x:np.broadcast_to(x,w.shape)
    f=np.stack([w,c,b,tagged,w*tagged,c*tagged,const([min(1,len(t)/220) for t in texts]),
        const(['?' in t for t in texts]),const([bool(re.search(r'\b(i|my|me|we)\b',t.lower())) for t in texts]),
        const([bool(re.search(r'\d|yesterday|ago|last |next ',t.lower())) for t in texts]),
        const(np.array(['when' in q for q in qs])[:,None]),const(np.linspace(0,1,len(texts)))],-1)
    adj=torch.tensor([a['session']==b['session'] for a,b in zip(turns,turns[1:])],dtype=torch.float32)[None,:,None]
    return torch.tensor(f,dtype=torch.float32),adj
class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(12,16),nn.Tanh())
        self.head=nn.Sequential(nn.Linear(48,16),nn.Tanh(),nn.Linear(16,1))
    def forward(self,x,adj):
        h=self.local(x);zero=torch.zeros_like(h[:,:1])
        prev=torch.cat([zero,h[:,:-1]*adj],dim=1)
        after=torch.cat([h[:,1:]*adj,zero],dim=1)
        return self.head(torch.cat([h,prev,after],dim=-1)).squeeze(-1)
def load():
    net=Graph()
    net.load_state_dict(torch.load('turngraph.pt',weights_only=True,map_location='cpu'))
    return net.eval()
def prepare(sample):
    turns=flatten(sample['conversation']);ix={t['id']:i for i,t in enumerate(turns)}
    rows=[]
    for j,r in enumerate(sample['qa']):
        if r.get('category')==5 or 'answer' not in r:continue
        ev=[ix[k] for k in set(r['evidence']) if k in ix]
        if not ev or len(ev)!=len(set(r['evidence'])):continue
        rows.append(dict(j=j,q=r['question'],e=ev,cat=r['category']))
    X,A=features(turns,[r['q'] for r in rows])
    Y=torch.zeros(X.shape[:2])
    for k,r in enumerate(rows):Y[k,r['e']]=1/len(r['e'])
    return turns,rows,X,A,Y
def main():
    torch.manual_seed(267);torch.set_num_threads(2)
    data=json.load(open('data/locomo10.json'))
    sets=[prepare(d) for d in data]
    print('train and test',[(len(t),len(r)) for t,r,*_ in sets])
    net=Graph();opt=torch.optim.AdamW(net.parameters(),lr=.012)
    for epoch in range(28):
        for j in torch.randperm(7):
            turns,rows,X,A,Y=sets[j]
            for idx in torch.randperm(len(rows)).split(48):
                loss=-(net(X[idx],A).log_softmax(1)*Y[idx]).sum(1).mean()
                opt.zero_grad();loss.backward();opt.step()
        if epoch%5==0:print('epoch',epoch+1,float(loss.detach()))
    torch.save(net.state_dict(),'turngraph.pt')
    test=[]
    for s in range(7,10):
        turns,rows,X,A,Y=sets[s]
        with torch.no_grad():
            scores={'tfidf':X[:,:,0],'graph':net(X,A),'no_edges':net(X,A*0)}
        for i,r in enumerate(rows):
            record=dict(s=s,j=r['j'],cat=r['cat'],gold=sorted(r['e']))
            for k,value in scores.items():record[k]=value[i].argsort(descending=True,stable=True)[:5].tolist()
            test.append(record)
    Path('retrieval.json').write_text(json.dumps(test))
    stats={}
    for name,part in [('overall',test),('multi',[r for r in test if len(r['gold'])>=2])]:
        for k in scores:
            m=np.array([[bool(set(r['gold'])&set(r[k])),set(r['gold']).issubset(r[k]),len(set(r['gold'])&set(r[k]))/len(r['gold'])] for r in part])
            stats[name+'_'+k]=[len(m),*m.mean(0).tolist()]
    print(stats);Path('recall.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
