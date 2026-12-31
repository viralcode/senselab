import numpy as np, json, sys, subprocess, wave, io
from pathlib import Path
from dataio import data
from run import SIZES,root
from senses import recordings
from PIL import Image
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
assets=out/'clips'
assets.mkdir(exist_ok=True)
wav,y,s,names=recordings()
x=data('mnist')[2]
with np.load(root/'cache'/'trials.npz') as f:ids,pos,z=f['ids'],f['pos'],f['z']
with np.load(root/'cache'/'features.npz') as f:visual,clean,wrong,idx=[f[k] for k in ['masked','clean','wrong','idx']]
with np.load(root/'cache'/'original.npz') as f:
    direct=f['audio']
    assert np.all(wrong==f['wrong']) and np.all(idx==f['idx'])
with np.load(root/'results'/'scores11.npz') as f:p=np.stack([f['learned'+str(n)] for n in SIZES])
rows=[]
def export(k):
    name='clip'+str(k)
    if True:
        (assets/(name+'.wav')).write_bytes(wav[k])
        subprocess.run(['ffmpeg','-y','-loglevel','error','-i','pipe:0','-af','adelay=120,apad=pad_dur=0.93','-ar','24000','-b:a','64k',str(assets/(name+'.mp3'))],input=wav[k],check=True)
    return name
for n in range(60):
    sp=np.unique(s)[n%6]
    c=(n+int(n//6))%10
    j=int(np.flatnonzero((s==sp)&(y==c))[0])
    k=wrong[j]
    for a,i in enumerate(ids[j]):
        for suffix in (['','m'] if a==pos[j] else ['']):
            xx=x[i].copy()
            if suffix:xx[9:19,:]=0
            Image.fromarray(xx).resize((140,140),Image.Resampling.NEAREST).save(assets/(str(i)+suffix+'.png'))
    rows.append(dict(sp=sp,d=int(y[j]),ans=int(pos[j]),ids=ids[j].tolist(),sounds=[export(j),export(k)],files=[names[t].split('/')[-1] for t in (j,k)],
        scores=(p[:,j]@z[j].T).round(8).tolist(),v=[visual[j].tolist(),clean[j].tolist()],
        audio=[direct[[j,k]].tolist(),p[-1,[j,k]].tolist()]))
assert len({r['sounds'][0] for r in rows})==60
(out/'cases.js').write_text('const cases='+json.dumps(rows,separators=(',',':'))+';')
print([(i,r['d'],np.argmax(r['scores'][0]),np.argmax(r['scores'][-1]),r['ans'],np.argmax(r['v'][0])) for i,r in enumerate(rows[:10])])
