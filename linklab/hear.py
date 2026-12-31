"""Use the supplied trained link memory to identify an isolated English digit."""
import sys,io,numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
from memory import Memory
from senses import feature,norm
from run import root
def infer(model,path):
    rate,u=wavfile.read(path)
    if u.dtype==np.uint8:u=u.astype(float)-128.
    u=u.astype(float)
    if u.ndim==2:u=u.mean(axis=1)
    if rate!=8000:
        g=gcd(8000,rate)
        u=resample_poly(u,8000//g,rate//g)
    if len(u)<700 or len(u)>24000 or np.max(abs(u))==0:raise ValueError("Use one spoken digit in a trimmed WAV, about 0.1–3 seconds.")
    buf=io.BytesIO()
    wavfile.write(buf,8000,u.astype('f'))
    vec=norm(feature(buf.getvalue())[None,:])
    return model.predict(vec)[0]
if __name__=='__main__':
    model=Memory.load(root/'results'/'fold0.npz')
    z=infer(model,sys.argv[1])
    for c in np.argsort(-z)[:3]:print('Digit',c,'relative score',round(z[c],4))
