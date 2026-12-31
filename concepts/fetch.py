from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,hashlib,os,time
root=Path('data');root.mkdir(exist_ok=True)
url="https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
size=2428923189
block=24*1024*1024
chunks=[root/f'part{i:04}' for i in range((size+block-1)//block)]
def get(i):
    lo=i*block;hi=min(size,lo+block)-1
    dst=chunks[i];tmp=dst.with_suffix('.tmp')
    if dst.exists() and dst.stat().st_size==hi-lo+1:return
    for attempt in range(4):
        r=subprocess.run(['curl','-fsS','-L','--max-time','120','-r',f'{lo}-{hi}',url,'-o',str(tmp)])
        if not r.returncode and tmp.stat().st_size==hi-lo+1:
            tmp.rename(dst);return
        print('error',i,r.returncode,tmp.stat().st_size if tmp.exists() else None,flush=True)
        time.sleep(2**attempt)
    raise RuntimeError(i)
with ThreadPoolExecutor(8) as ex:
    jobs=[ex.submit(get,i) for i in range(len(chunks))]
    for j,f in enumerate(as_completed(jobs)):
        f.result()
        if j%5==0:print(j+1,'of',len(chunks),flush=True)
md5=hashlib.md5()
with (root/'speech.tgz').open('wb') as o:
    for path in chunks:
        b=path.read_bytes()
        md5.update(b);o.write(b)
print('md5',md5.hexdigest(),flush=True)
assert md5.hexdigest()=='6b74f3901214cb2c2934e98196829835'
for path in chunks:path.unlink()
