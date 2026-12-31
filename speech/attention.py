"""A small speech Transformer and a matched-size dense control, same supervision."""
import numpy as np, torch, json
from torch import nn
from pathlib import Path
torch.set_num_threads(3)
a=json.load(open('split.json'));n=a['train'];v=a['validation']
X=torch.from_numpy(np.fromfile('data/keys').reshape(-1,208).astype('f'))*14
T=torch.from_numpy(np.fromfile('data/targets').reshape(-1,10).astype('f'))
y=np.fromfile('data/y',dtype='u1')[n:]
base=np.fromfile('data/beliefs2.bin').reshape(-1,10)
class SoundAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(26,48)
        self.pos=nn.Parameter(.18*torch.randn(1,8,48))
        self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(48,4,96,dropout=.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.out=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,10))
    def forward(self,x):
        tokens=x.reshape(-1,2,8,13).transpose(1,2).reshape(-1,8,26)
        return self.out(self.blocks(self.input(tokens)+self.pos).mean(1))
out={}
for name in ['transformer','dense']:
    torch.manual_seed(120)
    model=SoundAttention() if name=='transformer' else nn.Sequential(nn.Linear(208,120),nn.GELU(),nn.Dropout(.1),nn.Linear(120,112),nn.GELU(),nn.Dropout(.1),nn.Linear(112,10))
    print(name,'params',sum(p.numel() for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=18,eta_min=.00015)
    rng=torch.Generator().manual_seed(8)
    for epoch in range(18):
        model.train()
        for ids in torch.randperm(n,generator=rng).split(256):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(X[ids]),T[ids])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            logits=torch.cat([model(x) for x in X[n:n+v].split(256)])
            print(name,epoch+1,(logits.argmax(1).numpy()==y[:v]).mean(),flush=True)
    torch.save(model.state_dict(),name+'.pt')
    with torch.no_grad():
        p=torch.cat([model(x) for x in X[n:].split(256)]).softmax(1).numpy().astype(float)
    for k,q in [(name,p),('hybrid_'+name,(base+p)*.5)]:
        q.tofile('data/'+k+'.bin')
        ok=q.argmax(1)==y
        out[k]=dict(validation=int(ok[:v].sum()),test=int(ok[v:].sum()),test_pct=100*ok[v:].mean())
        print(k,out[k],flush=True)
Path('attention.json').write_text(json.dumps(out,indent=2))
