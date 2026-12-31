"""Cross-modal retrieval using sound/image anchor pairs. Speaker-disjoint evaluation."""
import io, zipfile, hashlib
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.fft import dct
from sklearn.neighbors import NearestNeighbors
from dataio import data, encode, fetch, root
from train import predict,soft
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
def feature(wav):
    rate,x=wavfile.read(io.BytesIO(wav))
    assert rate==8000
    x=x.astype(float)
    x=x/(np.max(np.abs(x))+1.e-8)
    x=np.r_[x[0],x[1:]-.97*x[:-1]]
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,100),200)[::80]
    power=abs(np.fft.rfft(frames*np.hanning(200),n=256))**2
    edges=700*(np.exp(np.linspace(np.log(1+60/700),np.log(1+4000/700),34))-1)
    f=np.linspace(0,4000,129)[:,None]
    filters=np.maximum(0,np.minimum((f-edges[:-2])/(edges[1:-1]-edges[:-2]),(edges[2:]-f)/(edges[2:]-edges[1:-1])))
    c=dct(np.log(power@filters+1e-7),type=2,norm='ortho',axis=-1)[:,1:14]
    c*=1+10*np.sin(np.arange(1,14)*np.pi/22)
    trajectory=np.array([v.mean(0) for v in np.array_split(c,8)])
    return np.r_[norm(trajectory.ravel()),norm((trajectory-trajectory.mean(0)).ravel())]
def recordings():
    p=fetch('https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/tags/v1.0.10','digits.zip')
    with zipfile.ZipFile(p) as z:
        names=sorted(n for n in z.namelist() if '/recordings/' in n and n.endswith('.wav'))
        assert len(names)==3000
        wav=[z.read(n) for n in names]
    tokens=[n.split('/')[-1][:-4].split('_') for n in names]
    labels=np.array([int(v[0]) for v in tokens])
    speakers=np.array([v[1] for v in tokens])
    return wav,labels,speakers,names
def run():
    wav,y,s,names=recordings()
    sound=norm(np.stack([feature(w) for w in wav]))
    out=root/'results'
    trainx,trainy,testx,testy=data('mnist')
    with np.load(out/'mnist_peer11.npz') as f:
        p,X,mean,pc=[f[k] for k in ['p','X','mean','components']]
    rng=np.random.default_rng(731)
    imageid=np.zeros(len(y),int)
    for c in range(10):
        imageid[y==c]=rng.choice(np.where(testy==c)[0],(y==c).sum(),replace=False)
    assert len(set(imageid))==len(imageid)
    nn=NearestNeighbors(n_neighbors=16,algorithm='brute').fit(X)
    damaged=testx[imageid].copy()
    damaged[:,9:19,:]=0
    xt=encode(damaged,mean,pc)
    visual=predict(p,xt,nn.kneighbors(xt,return_distance=False))
    clean=np.load(out/'mnist_peer11.npy')[imageid]
    train_ids=np.concatenate([rng.choice(np.where(trainy==c)[0],25,replace=False) for c in range(10)])
    # Each sound is linked to an image, whose output distribution provides its value.
    anchor=soft(predict(p,X[train_ids],nn.kneighbors(X[train_ids],return_distance=False)))
    # Independent conflicting cue, drawn from a different digit spoken by the same person.
    wrong=np.empty(len(y),int)
    for speaker in np.unique(s):
        for c in range(10):
            wrong[(s==speaker)&(y==c)]=rng.permutation(np.where((s==speaker)&(y==((c+1)%10)))[0])
    assert np.all(y[wrong]!=y) and np.all(s[wrong]==s)
    frames=[]
    for n in (1,5,25):
        audio=np.zeros((len(y),10))
        for j,speaker in enumerate(np.unique(s)):
            test=s==speaker
            speakers=np.unique(s[~test])
            support=[]
            for c in range(10):
                for k in range(n):
                    sp=speakers[(k+j)%5]
                    pool=np.where((y==c)&(s==sp))[0]
                    support.append(rng.choice([v for v in pool if v not in support]))
            assert all(s[v]!=speaker for v in support)
            keys=sound[support]
            # No fold query label is passed into retrieval or prediction.
            values=anchor.reshape(10,25,10)[:,:n].reshape(-1,10)
            audio[test]=soft(sound[test]@keys.T/.06)@values
        def mix(z,q):
            return z+np.log(q+1.e-6)
        variants=dict(clean=clean,masked=visual,sound=np.log(audio+1.e-6),
            both=mix(visual,audio),conflict=mix(visual,audio[wrong]),both_clean=mix(clean,audio),conflict_clean=mix(clean,audio[wrong]))
        df=pd.DataFrame(dict(shots=n,speaker=s,digit=y,image=imageid,clip=np.arange(len(y)),mismatch=wrong))
        for key,z in variants.items():df[key]=z.argmax(1)
        frames.append(df)
        if n==5:np.savez(out/'cues.npz',audio=audio,visual=visual,clean=clean,wrong=wrong,idx=imageid)
        print(n,{k:round((v.argmax(1)==y).mean(),5) for k,v in variants.items()},flush=True)
        print('per speaker',(df[list(variants)].eq(df.digit,axis=0)).groupby(df.speaker).mean())
    pd.concat(frames).to_csv(out/'senses.csv',index=False)
if __name__=='__main__':run()
