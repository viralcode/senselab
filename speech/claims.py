"""Train independent support and contradiction networks with a joint decision loss."""
import json,csv,numpy as np,torch
from torch import nn
from pathlib import Path
from scipy.special import softmax,expit
torch.manual_seed(441)
torch.set_num_threads(2)
a=json.load(open('split.json'));n=a['train'];v=a['validation'];t=a['test']
X=np.fromfile('data/keys').reshape(-1,208)
Y=np.fromfile('data/y',dtype='u1')[n:]
ids=np.fromfile('data/final',dtype='<i4').reshape(-1,6)[n:]
sim=np.einsum('ij,ikj->ik',X[n:],X[ids])
weights=softmax(np.c_[sim,np.full(len(Y),.48)]/.095,axis=1)[:,:6]
Z=np.fromfile('data/Z.bin').reshape(n,10)[ids]
P=np.fromfile('data/beliefs2.bin').reshape(-1,10)
# For every possible digit, its own evidence. No true labels in any feature.
votes=np.eye(10)[Z.argmax(-1)]
feats=np.stack([P,softmax(np.einsum('ik,ikc->ic',weights,Z),axis=1),
   votes.mean(1),np.einsum('ik,ikc->ic',weights,votes),
   (sim[:,:,None]*votes).max(1),np.broadcast_to(sim[:,0,None],P.shape)],axis=-1)
rival=(P[:,None,:]-2*np.eye(10)[None,:,:]).argmax(2)
other=feats[np.arange(len(Y))[:,None],rival]
target=np.eye(10)[Y]
sp=np.array([r['speaker'] for r in list(csv.DictReader(open('manifest.csv')))[n:]])
dev_ids=np.random.default_rng(91).permutation(np.unique(sp[:v]))[:50]
fit=np.flatnonzero(~np.isin(sp[:v],dev_ids));dev=np.flatnonzero(np.isin(sp[:v],dev_ids))
test=np.arange(v,v+t)
print('Verifier fit / development / test',len(fit),len(dev),len(test))
def head():return nn.Sequential(nn.Linear(6,12),nn.Tanh(),nn.Linear(12,1))
yes,no=head(),head()
A,B,T=[torch.tensor(x,dtype=torch.float32) for x in (feats,other,target)]
optim=torch.optim.AdamW([*yes.parameters(),*no.parameters()],lr=.009)
def scores(ix):return yes(A[ix]).squeeze(-1),no(B[ix]).squeeze(-1)
bce=nn.BCEWithLogitsLoss(reduction='none')
for epoch in range(28):
    for i in torch.randperm(len(fit)).split(128):
        ix=fit[i.numpy()]
        u,w=scores(ix);y=T[ix]
        # Total weight 1/2 for the true digit and 1/2 across all nine false claims.
        loss=((bce(u-w,y)+.25*(bce(u,y)+bce(w,1-y)))*(y/2+(1-y)/18)).sum(1).mean()
        optim.zero_grad();loss.backward();optim.step()
def dump(net):return [p.detach().numpy().tolist() for p in net.parameters()]
Path('web/model/verifier.json').write_text(json.dumps(dict(support=dump(yes),contradict=dump(no))))
u,w=[x.detach().numpy() for x in scores(np.arange(len(Y)))]
score=expit(u-w)
def acc(guess,ix):
    correct=(guess==target)[ix]
    pos=correct[target[ix].astype(bool)].mean()
    neg=correct[~target[ix].astype(bool)].mean()
    hard=correct[np.arange(len(ix)),rival[ix,Y[ix]]].mean()
    return {'accept_true':pos,'reject_false':neg,'balanced':.5*(pos+neg),'reject_strongest_false':hard,'balanced_hard':.5*(pos+hard)}
threshold=max(np.arange(.01,1.,.01),key=lambda th:acc(P>=th,dev)['balanced'])
metrics={'fit_recordings':len(fit),'dev_recordings':len(dev),'threshold':threshold}
for k,g in [('top_digit',P==P.max(-1,keepdims=True)),('thresholded_base',P>=threshold),('support_only',u>=0),('contradict_only',w<0),('paired',score>=.5)]:
    metrics[k]=acc(g,test)
    print(k,metrics[k])
metrics['paired']['accepted_true_count']=int((score[test,Y[test]]>=.5).sum())
metrics['paired']['rejected_false_count']=int((score[test][target[test]==0]<.5).sum())
metrics['paired']['top_digit_accuracy']=float((score[test].argmax(1)==Y[test]).mean())
print('decision threshold on base',threshold,metrics['paired'])
Path('claims.json').write_text(json.dumps(metrics,indent=2))
np.savez_compressed('claim-scores.npz',support=expit(u),contradiction=expit(w),paired=score,fit=fit,dev=dev,test=test)
score[test].astype('d').tofile('data/claim.bin')
