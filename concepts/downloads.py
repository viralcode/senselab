"""Fetch public benchmark / language reader files and check against run digests."""
from pathlib import Path
import hashlib,subprocess,sys
expected={f:h for h,f in [row.split() for row in Path('downloads.sha256').read_text().splitlines()]}
for f,h in expected.items():
    if 'qwen' in f and '--reader' not in sys.argv:continue
    p=Path(f);p.parent.mkdir(exist_ok=True,parents=True)
    url=('https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/'+p.name if 'qwen' in f else 'https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json')
    if not p.is_file():subprocess.run(['curl','--retry','2','-fsSL',url,'-o',f],check=True)
    with open(f,'rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==h,f+' differs from recorded version'
    print('Verified',p)
