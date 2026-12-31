"""Fetch optional original datasets into ignored paths. Preserve existing files and verify content."""
import argparse,subprocess,sys,hashlib,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('dataset',choices=['mnist','speech','dialogue','reader','all'])
name=p.parse_args().dataset
def download(url,path,expected):
 path.parent.mkdir(exist_ok=True,parents=True)
 tmp=path.with_suffix('.partial')
 x=path if path.exists() else tmp
 if not path.exists():
  subprocess.run(['curl','--retry','3','-fL',url,'-o',str(tmp)],check=True)
 with open(x,'rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise SystemExit(f'Checksum mismatch for {x}')
 if x==tmp:os.replace(tmp,path)
 print('Verified',path)
if name in ['mnist','all']:
 download('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',root/'image_experiments/data/mnist.npz','731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1')
if name in ['speech','all']:
 download('https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz',root/'speech/data/speech.tgz','af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58')
if name in ['dialogue','all','reader']:
 subprocess.run([sys.executable,'downloads.py']+(['--reader'] if name=='reader' else []),cwd=root/'concepts',check=True)
