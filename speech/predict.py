"""Inference on a WAV containing a single English digit. No label metadata is used."""
from pathlib import Path
import io,sys,math
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import softmax
from preprocess import trim
from features import feature,norm

def encode(wav):
    sr,x=wavfile.read(wav)
    x=x.astype(float)
    if x.ndim==2:x=x.mean(axis=1)
    if len(x)<sr*.1 or len(x)>sr*10:raise ValueError('Use one isolated digit (0.1 to 10 seconds)')
    d=math.gcd(sr,8000)
    x=trim(resample_poly(x,8000//d,sr//d))
    out=io.BytesIO()
    wavfile.write(out,8000,x.astype('f'))
    return norm(feature(out.getvalue())[None,:])[0]
def run(model,X):
    K,Z,B,C=model
    s=X@K.T
    ids=np.argpartition(-s,5,axis=1)[:,:6]
    logits=np.take_along_axis(s,ids,axis=1)
    weights=softmax(np.c_[logits,np.full(len(X),.48)]/.095,axis=1)[:,:6]
    evidence=np.einsum('ij,ijk->ik',weights,Z[ids])
    h=np.tanh(np.einsum('ik,cjk->icj',X,B[:,:,:208])+evidence[:,:,None]*B[None,:,:,208])
    return softmax(evidence+.45*np.einsum('icj,cj->ic',h,C),axis=1)
def load(file):
    with np.load(file) as m:return [m[k].astype(float) for k in ('K','Z','B','C')]
if __name__=='__main__':
    if len(sys.argv)<2:sys.exit('python predict.py sample.wav')
    m=load(Path(__file__).with_name('speech-model.npz'))
    for f in sys.argv[1:]:
        p=run(m,encode(f)[None,:])[0]
        print(f,'  '.join(f'{c} ({p[c]:.1%})' for c in np.argsort(-p)[:3]))
