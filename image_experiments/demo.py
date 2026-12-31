from senses import recordings,root,data
import numpy as np, json,base64
wav,y,s,names=recordings()
with np.load(root/'results'/'cues.npz') as f:aud,z,clean,wrong,idx=[f[k] for k in ['audio','visual','clean','wrong','idx']]
x=data('mnist')[2]
def b64(a):return base64.b64encode(a).decode()
cases=[]
for speaker in np.unique(s):
    for digit in range(10):
        j=int(np.where((s==speaker)&(y==digit))[0][0])
        k=wrong[j]
        cases.append(dict(name=speaker,digit=digit,ref=int(idx[j]),pixel=b64(x[idx[j]].tobytes()),a=[aud[j].tolist(),aud[k].tolist()],clip=[b64(wav[j]),b64(wav[k])],files=[names[i].split('/')[-1] for i in (j,k)],v=[z[j].tolist(),clean[j].tolist()]))
# Open on an illustrative success, all cases accessible.
first=next(i for i,c in enumerate(cases) if np.argmax(c['v'][0])!=c['digit'] and np.argmax(c['v'][0]+np.log(np.array(c['a'][0])+1.e-6))==c['digit'])
(root/'SenseLab.html').write_text((root/'demo-template.html').read_text().replace('PAYLOAD_HERE',json.dumps(cases)).replace('START_INDEX',str(first)))
