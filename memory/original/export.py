import json,shutil
from pathlib import Path
from choose import read
root=Path('app')
def write(file,obj):
    (root/file).write_text(json.dumps(obj,separators=(',',':')))
index=[]
for split in ('arc','arc2'):
    tasks,results,labels=read(split),read(split+'-final'),read(split+'-targets')
    compact={}
    for k,task in tasks.items():
        index.append([split,k])
        r=results[k];source=r['choices']['combined']
        compact[k]=dict(method=source,grid=r['pred'][source],old=r['pred'][r['choices']['baseline']],detail=r['details'][source])
    write(split+'.json',tasks)
    write(split+'-scores.json',compact)
    write(split+'-key.json',labels)
write('index.json',index)
shutil.copy('growing.js',root/'growing.js')
(root/'neural.js').write_text(Path('neural.cjs').read_text().replace("const Net=require('./growing.js');","const Net=typeof require==='function'?require('./growing.js'):GrowingNet;"))
