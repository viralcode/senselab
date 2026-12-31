"""Reference methods on identical sound features and image supervision."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.neural_network import MLPClassifier
a=json.load(open('split.json'));n=a['train'];v=a['validation']
X=np.fromfile('data/keys').reshape(-1,208)
y=np.fromfile('data/y',dtype='u1')
T=np.fromfile('data/targets').reshape(-1,10)
I=np.fromfile('data/final',dtype='<i4').reshape(-1,6)[n:]
S=np.einsum('ij,ikj->ik',X[n:],X[I])
vote=np.einsum('ik,ikc->ic',softmax(S/.095,axis=1),T[I])
def score(name,p):
    print(name,'val',np.sum(p[:v].argmax(1)==y[n:n+v]),'test',np.sum(p[v:].argmax(1)==y[n+v:]))
    p.tofile('data/'+name+'.bin')
score('vote',vote)
# Using the highest-scoring image class for each target. No audio labels in fit.
model=MLPClassifier(hidden_layer_sizes=(128,),batch_size=256,max_iter=35,random_state=23,tol=0.0)
model.fit(X[:n],T.argmax(1))
score('shared',model.predict_proba(X[n:]))
np.savez_compressed('shared.npz',A=model.coefs_[0],b=model.intercepts_[0],C=model.coefs_[1],d=model.intercepts_[1])
print('epochs',model.n_iter_)
