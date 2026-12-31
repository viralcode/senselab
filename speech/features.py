import numpy as np, io
from scipy.io import wavfile
from scipy.fft import dct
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
