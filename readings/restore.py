"""Verify an existing checkout or restore the packaged corpus and full model."""
from pathlib import Path
import hashlib,gzip,os,shutil,tempfile
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
 digest,name=line.split()
 out=root/name
 if out.exists():
  assert hashlib.sha256(out.read_bytes()).hexdigest()==digest,f'{name} differs, move it aside before restoring'
  print(name,'verified')
  continue
 with tempfile.NamedTemporaryFile(dir=root,delete=False) as temp:
  file=Path(temp.name)
  if name=='passages.json':
   with gzip.open(root/'passages.json.gz') as source:shutil.copyfileobj(source,temp)
  else:
   for i in (0,1):
    with open(root/f'linked.part{i}','rb') as source:shutil.copyfileobj(source,temp)
 if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
  file.unlink()
  raise ValueError('Checksum mismatch for '+name)
 os.replace(file,out)
 print(name,'restored')
