"""Extract Google Speech Commands v2 digits, keep speaker groups disjoint."""
from pathlib import Path
import tarfile,hashlib,io,struct,csv,sys,time
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from features import feature,norm
from multiprocessing import Pool
data=Path('data')
names='zero one two three four five six seven eight nine'.split()
class Stream:
    def __init__(self): self.at=0; self.f=None
    def read(self,n):
        result=b''
        while len(result)<n:
            if self.f is None:
                if self.at>=97: break
                end=time.time()+300
                f=data/f'part{self.at:04}'
                while not f.exists():
                    if time.time()>end:raise TimeoutError(f)
                    time.sleep(.25)
                self.f=f.open('rb')
            z=self.f.read(n-len(result))
            if not z:
                self.f.close()
                self.f=None
                self.at+=1
            result+=z
        return result
def records():
    source=Stream() if '--stream' in sys.argv else (data/'speech.tgz').open('rb')
    with tarfile.open(fileobj=source,mode='r|gz',bufsize=1024*1024) as t:
        for f in t:
            key=f.name.removeprefix('./')
            if not f.isfile():continue
            if key in ('validation_list.txt','testing_list.txt','LICENSE','README.md'):
                (data/key).write_bytes(t.extractfile(f).read())
            elif key.split('/')[0] in names and key.endswith('.wav'):
                yield key,t.extractfile(f).read()
def trim(x):
    # One-second commands include leading/trailing silence. Crop around energy.
    e=np.sqrt(np.mean(np.pad(x,(0,-len(x)%80)).reshape(-1,80)**2,axis=1))
    threshold=min(.3*e.max(),max(.075*e.max(),2.5*np.percentile(e,10)))
    valid=np.flatnonzero(e>threshold)
    if not len(valid):return x
    a=max(0,(valid[0]-3)*80);b=min(len(x),(valid[-1]+4)*80)
    return x[a:b] if b-a>=800 else x
def compute(item):
    key,w=item
    rate,x=wavfile.read(io.BytesIO(w))
    assert rate==16000 and x.ndim==1
    a=trim(resample_poly(x.astype(float),1,2))
    buf=io.BytesIO()
    wavfile.write(buf,8000,a.astype('f'))
    vec=norm(feature(buf.getvalue())[None,:])[0]
    return key,key.split('/')[1].split('_nohash_')[0],names.index(key.split('/')[0]),hashlib.sha256(w).hexdigest(),vec
def main():
    rows=[]
    with Pool(5) as pool:
        for row in pool.imap(compute,records(),chunksize=64):
            if len(rows)%2500==0:print(len(rows),row[0],flush=True)
            rows.append(row)
    paths,spk,y,digest,x=map(np.asarray,zip(*rows))
    valid=set((data/'validation_list.txt').read_text().splitlines())
    test=set((data/'testing_list.txt').read_text().splitlines())
    split=np.array([2 if p in test else 1 if p in valid else 0 for p in paths])
    for a in range(3):
        print('split',a,(split==a).sum(),'speakers',len(set(spk[split==a])),np.bincount(y[split==a]))
        for b in range(a):
            assert not set(spk[split==a]).intersection(spk[split==b])
            print('Duplicate audio across',a,b,len(set(digest[split==a]).intersection(digest[split==b])))
    assert np.isfinite(x).all() and len(set(paths))==len(paths)
    np.savez(data/'speech.npz',X=x,y=y,spk=spk,digest=digest,paths=paths,split=split)
if __name__=='__main__':main()
