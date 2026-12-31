import numpy as np,json,sys,csv,tarfile
from pathlib import Path
from scipy.signal import firwin
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
a=json.load(open('split.json'))
rows=list(csv.DictReader(open('manifest.csv')))
test=rows[a['train']+a['validation']:]
cases=np.random.default_rng(782).choice(len(test),30,replace=False)
files={test[t]['file']:i for i,t in enumerate(cases)}
with tarfile.open('data/speech.tgz','r|gz',bufsize=1048576) as tar:
    for f in tar:
        p=f.name.removeprefix('./')
        if p in files:(out/f'{files[p]}.wav').write_bytes(tar.extractfile(f).read())
assert all((out/f'{i}.wav').exists() for i in range(30))
(out/'clips.json').write_text(json.dumps([dict(file=test[t]['file'],digit=int(test[t]['digit']),row=int(t)) for t in cases]))
(out/'filter.json').write_text(json.dumps(firwin(41,.5,window=('kaiser',5.)).tolist()))
