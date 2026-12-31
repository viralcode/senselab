"""Score a cropped light-on-dark MNIST or Fashion-MNIST style image."""
import argparse, numpy as np
from PIL import Image,ImageOps
from dataio import root,encode
from train import predict,soft
def infer(task,image):
    model=root/'results'/(task+'_peer11.npz')
    if not model.is_file(): model=root/(task+'_peer11.npz')
    with np.load(model) as f:
        q=encode(image.reshape(1,28,28),f['mean'],f['components'])
        d=np.linalg.norm(f['X']-q,axis=1)
        ids=np.argsort(d)[:16][None,:]
        return soft(predict(f['p'],q,ids))[0]
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--task',choices=['mnist','fashion'],default='mnist')
    parser.add_argument('--invert',action='store_true')
    a=parser.parse_args()
    im=Image.open(a.image).convert('L').resize((28,28),Image.Resampling.LANCZOS)
    if a.invert:im=ImageOps.invert(im)
    labels=list('0123456789') if a.task=='mnist' else ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
    vals=infer(a.task,np.asarray(im))
    for i in np.argsort(-vals)[:3]:print(labels[i],round(float(vals[i]),5))
