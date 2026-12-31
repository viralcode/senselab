from train import *
import zipfile
out=Path('phone')
net=dict(np.load('model/encoder.npz'))
rng=np.random.default_rng(177)
np.concatenate([net[k].ravel() for k in ('mu','sd','w1','b1','w2','b2')]+[rng.normal(size=255*8),rng.normal(0,.6,size=1000*4*9)]).astype('<f4').tofile(out/'weights.bin')
support=[];challenge=[]
with zipfile.ZipFile('ref/re_arc.zip') as z:
 for k in novel:
  data=json.loads(z.read('re_arc/tasks/'+k+'.json'))
  support.append([data[i] for i in split[k]['support']])
  challenge.extend([data[i] for i in split[k]['test']])
order=np.random.default_rng(801).permutation(len(challenge))
for name,data in [('teach',support),('challenge',[challenge[i] for i in order]),('answers',[int(i)//90 for i in order]),('ids',novel)]:
 (out/(name+'.json')).write_text(json.dumps(data,separators=(',',':')))
