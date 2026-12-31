"""Predictions from demonstrations + query inputs only. Expects data/<split>.json."""
import json,numpy as np,subprocess,sys,time,atexit,os
from pathlib import Path
from multiprocessing import Pool
import spatial,original
def init(components):
    global node,methods
    methods=components
    if 'neural' in methods:
        node=subprocess.Popen(['node','neural.cjs'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        atexit.register(node.stdin.close)
def solve(item):
    key,inp=item;train,queries=inp['train'],inp['queries']
    predictions={};log={}
    for name in methods:
        if name=='neural':
            task=spatial.growdata(train,queries)
            node.stdin.write(json.dumps(task)+'\n');node.stdin.flush()
            result=json.loads(node.stdout.readline())
            for tag in ['neural','nearest','weighted']:predictions[tag]=result.pop(tag)
            log[name]=result
        else:
            fn=original.rule if name=='prior' else __import__(name).solve
            desc,pred=fn(train,queries)
            if pred is None:continue
            predictions[name]=pred;log[name]=desc
    for name,grids in predictions.items():
        assert len(grids)==len(queries),(key,name)
        for g in grids:
            a=np.asarray(g)
            assert a.ndim==2 and 1<=min(a.shape)<=max(a.shape)<=30 and a.dtype.kind in 'iu' and a.min()>=0 and a.max()<=9,(key,name)
    return key,dict(pred=predictions,details=log)
def run():
    dataset,tag,components=sys.argv[1:4]
    inputs=json.loads(Path('data/'+dataset+'.json').read_text())
    file=Path('data/'+dataset+'-'+tag+'.json')
    start=time.time()
    with Pool(int(os.environ.get('WORKERS','4')),initializer=init,initargs=(components.split(','),)) as pool:
        answers={}
        for k,r in pool.imap_unordered(solve,inputs.items(),chunksize=2):
            answers[k]=r
            if len(answers)%50==0:print(dataset,tag,len(answers),round(time.time()-start,1),flush=True)
    file.write_text(json.dumps(answers,sort_keys=True,separators=(',',':')))
    print('done',dataset,tag,len(answers),round(time.time()-start,1))
if __name__=='__main__':run()
