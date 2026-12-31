from pathlib import Path
import numpy as np,json,subprocess,tempfile,sys
from graph import gradient,back,norm
from memory import Library,extract,recall
from online import teach,read
from train import known,novel
# Check a neighbor's internal and output derivatives against the loss on another node.
x=np.array([[.2,.8],[.3,.7]])
w=np.array([[[.1,.9]],[[.5,.1]]]);v=np.array([[.2],[.7]])
def fun():
 h=np.tanh(np.einsum('ijk,ik->ij',w,x));s=(2+(h*v).sum(1))*np.array([.6,.4])
 return np.log(np.exp(s).sum())-s[0],h,np.exp(s)/np.exp(s).sum()
loss,h,p=fun()
d=back(np.array([[0,1]]),np.array([[.6,.4]]),np.array([0,1]),np.array([p-[1,0]]))
dw,dv=gradient(h,v,x,d)
for q,i,g in [(w,(1,0,1),dw),(v,(1,0),dv)]:
 q[i]+=1e-5;a=fun()[0];q[i]-=2e-5;b=fun()[0];q[i]+=1e-5
 assert abs((a-b)/2e-5-g[i])<1e-6 and abs(g[i])>1e-5
print('Peer and internal derivatives pass')
lib=Library();m=lib.m
assert len(m['k'])==313698 and len(lib.labels)==349 and not set(novel)&set(lib.labels)
assert m['edges'].shape==(313698,6)
for i in range(0,len(m['y']),10000):
 sl=slice(i,i+10000);k=m['k'][sl]
 a=norm(np.c_[k@m['projection'],np.ones(len(k),'f')])
 y=2+(np.tanh(np.einsum('ijk,ik->ij',m['w'][sl],a))*m['v'][sl]).sum(1)
 assert np.allclose(y,m['value'][sl],atol=.0001)
print('Saved network weights reproduce all memory outputs')
for name in ('arc','arc2'):
 r=json.load(open('results/'+name+'-predictions.json'))
 truth=json.load(open('original/data/'+name+'-targets.json'))
 for method in ['old','combined','encoder']:
  cnt=sum(t[method]==truth[k] for k,t in r.items())
  assert cnt==json.load(open('results/report.json'))[name][method]
 print(name,'passed',cnt)
with tempfile.TemporaryDirectory() as folder:
 bank=Path(folder)/'m.npz'
 def run(path,*args):
  return subprocess.check_output([sys.executable,'online.py',path,'--bank',bank,*args],text=True)
 for name,label in [('teach-a','mirror'),('teach-b','change color')]:
  run('examples/'+name+'.json','--teach',label)
 m=dict(np.load(bank))
 assert len(m['labels'])==2
 out=json.loads(run('examples/test.json'))
 assert out['personal'][0]=='mirror',out
 run('examples/teach-a.json','--teach','flip')
 m=dict(np.load(bank));assert 'mirror' not in m['labels'] and len(m['k'])==2
 print('Independent processes saved, recalled and corrected lessons')
for k in json.load(open('results/report.json'))['arc']['gained']:
 path='examples/'+k+'.json'
 out=json.loads(subprocess.check_output([sys.executable,'online.py',path,'--bank','examples/empty.npz']))
 assert out['grids']==json.load(open('original/data/arc-targets.json'))[k]
 print(k,out['executed'],'passed')
