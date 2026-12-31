from pathlib import Path
import json,numpy as np,tarfile
a=np.load('data/words.npz');tr=json.load(open('trials.json'))
indices=tr['trials'][0]['unlabeled']
test=tr['test'][:25]
train=tr['trials'][0]['support']
labels=tr['classes'];S=a['paths']
y=a['y']
Path('web/examples.json').write_text(json.dumps(dict(x=a['X'][indices].round(9).tolist(),cut=tr['cut'],names=labels,support=[[indices.index(k) for k in row] for row in train],files=S[indices].tolist(),test=S[test].tolist()),separators=(',',':')))
needed={S[k]:str(i) for i,k in enumerate(test)}
with tarfile.open('data/speech.tgz','r|gz',bufsize=1048576) as t:
    for f in t:
        k=f.name.removeprefix('./')
        if k in needed:Path('web/samples/'+needed.pop(k)+'.wav').write_bytes(t.extractfile(f).read())
        if not needed:break
assert not needed
