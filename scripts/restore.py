"""Reconstruct datasets and model arrays locally. No network access is required."""
from pathlib import Path
import os,hashlib,json,shutil,tempfile
root=Path(__file__).resolve().parents[1]
def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def restore():
 for name,d in json.loads((root/'weights/manifest.json').read_text()).items():
  target=root/name
  if target.exists():
   if digest(target)!=d['sha256']:raise SystemExit(f'{name} differs. Move it aside before restoring.')
   print(name,'verified');continue
  with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
   for part in d['parts']:
    with (root/'weights'/part).open('rb') as src:shutil.copyfileobj(src,out)
  path=Path(out.name)
  if digest(path)!=d['sha256']:
   path.unlink()
   raise SystemExit(f'{name} failed checksum')
  os.replace(path,target);print(name,'restored')
if __name__=='__main__':restore()
