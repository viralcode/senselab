import hashlib,zipfile,json,subprocess,random
from pathlib import Path
from collections import Counter
p=Path('ref/re_arc.zip')
if not p.exists():subprocess.run(['curl','--retry','2','-fsSL','https://raw.githubusercontent.com/michaelhodel/re-arc/main/re_arc.zip','-o',str(p)],check=True)
assert hashlib.sha256(p.read_bytes()).hexdigest()=='4a7c309499f450eb47c2117fa06f3c97fe741cf6e7912579c0b5b8cc759e9ac4'
Path('cache').mkdir(exist_ok=True)
with zipfile.ZipFile(p) as z:
 files=sorted(k for k in z.namelist() if k.startswith('re_arc/tasks/') and k.endswith('.json'))
 assert len(files)==400
 def extract(group):
  with zipfile.ZipFile(p) as src:
   proc=subprocess.Popen(['node','features.cjs'],stdin=subprocess.PIPE)
   for file in group:
    proc.stdin.write(b'["'+Path(file).stem.encode()+b'",'+src.read(file).replace(b'\n',b'')+b']\n')
   proc.stdin.close()
   assert proc.wait()==0
 import concurrent.futures
 with concurrent.futures.ThreadPoolExecutor(5) as ex:list(ex.map(extract,[files[i::5] for i in range(5)]))
ids=[Path(x).stem for x in files if Path(x).stem not in json.load(open('original/data/excluded-dev.json'))]
novel=sorted(random.Random(308).sample(ids,50))
hashes={k:json.load(open('cache/'+k+'.json')) for k in ids}
counts=Counter(h for row in hashes.values() for h in row)
split={}
for k in ids:
 valid=[i for i,h in enumerate(hashes[k]) if h and counts[h]==1]
 random.Random(k).shuffle(valid)
 n=min(900,len(valid)-90)
 assert n>20,(k,n)
 split[k]=dict(train=valid[:n] if k not in novel else [],support=valid[:20] if k in novel else [],test=valid[-90:])
print('blocked',counts[None],'train',sum(len(r['train']) for r in split.values()),'test',len(split)*90,'novel',novel)
Path('results/split.json').write_text(json.dumps(split,separators=(',',':')))
