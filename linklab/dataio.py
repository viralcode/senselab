"""Public datasets loaded from original package locations, PCA fitted to train only."""
from pathlib import Path
import gzip, hashlib, urllib.request
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parent
def fetch(url,name):
    p=root/'data'/name
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(url,p.with_suffix('.part'))
        p.with_suffix('.part').rename(p)
    return p
def data(task):
    if task=='mnist':
        p=fetch("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz","mnist.npz")
        assert hashlib.sha256(p.read_bytes()).hexdigest()=='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
        with np.load(p) as t:return [t[k] for k in ['x_train','y_train','x_test','y_test']]
    assert task=='fashion'
    out=[]
    for name,md5 in [('train-images-idx3-ubyte.gz','8d4fb7e6c68d591d4c3dfef9ec88bf0d'),('train-labels-idx1-ubyte.gz','25c81989df183df01b3e8a0aad5dffbe'),('t10k-images-idx3-ubyte.gz','bef4ecab320f06d8554ea6380940ec79'),('t10k-labels-idx1-ubyte.gz','bb300cfdad3c16e7a12a480ee83cd310')]:
        p=fetch('https://storage.googleapis.com/tensorflow/tf-keras-datasets/'+name,name)
        assert hashlib.md5(p.read_bytes()).hexdigest()==md5
        arr=np.frombuffer(gzip.decompress(p.read_bytes()),dtype='uint8',offset=16 if 'images' in name else 8)
        out.append(arr.reshape(-1,28,28) if 'images' in name else arr)
    return out
def encode(images,mean,components):
    x=(images.reshape(len(images),-1).astype('f')/255-mean)@components.T
    return np.ascontiguousarray(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8))
def prepare(task):
    x,y,t,u=data(task)
    assert x.shape==(60000,28,28) and t.shape==(10000,28,28)
    print(task,'data loaded',flush=True)
    with threadpool_limits(limits=2,user_api='blas'):
        pca=PCA(48,svd_solver='randomized',random_state=120).fit(x.reshape(len(x),-1).astype('f')/255)
        X,T=[encode(i,pca.mean_,pca.components_) for i in (x,t)]
    print(task,'train-only PCA done',flush=True)
    with threadpool_limits(limits=1,user_api='blas'):
        nn=NearestNeighbors(n_neighbors=16,algorithm='brute',metric='euclidean').fit(X)
        ids=nn.kneighbors(np.vstack((X,T)),return_distance=False).astype('i')
    assert np.all(ids[:60000,0]==np.arange(60000))
    print(task,'neighbors done',flush=True)
    np.savez(root/'data'/(task+'_ready.npz'),X=X,T=T,y=y.astype('i'),u=u.astype('i'),ids=ids[:len(X)],test=ids[len(X):],mean=pca.mean_,components=pca.components_)
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:prepare(name)
