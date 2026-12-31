"""Independent worlds for the fixed-link control and a task-specific rule."""
from mutual import (argparse, mp, np, Path, fit, measure, predict, adapt, mv,
                    objective, check_lengths, N, write_csv)

def evaluate(seed):
    control=[measure(seed,mode) for mode in ('equal','equal_blocked')]
    rows=[]
    for training in ('mutual','equal'):
        p,data,(rot,held,T),commands,net = fit(seed,training)
        assert check_lengths(data)
        for i,pair in enumerate(held):
            for j,x in enumerate(T[:4]):
                for mode in ('frozen','project','replay','constraint'):
                    local = p if mode in ('frozen','project') else adapt(p,data,commands,pair,x,mode,training)
                    end,_ = predict(local,commands,pair,x)
                    if mode=='project':
                        end *= np.linalg.norm(x)/max(np.linalg.norm(end),1e-12)
                    truth = mv(rot[pair[1]],mv(rot[pair[0]],x))
                    recall=np.sqrt(2*objective(local,data,net,N)[0]/N)
                    rows.append(dict(seed=seed,training=training,pair=i,point=j,mode=mode,
                                     error=np.linalg.norm(end-truth),recall_rmse=recall))
    return control,rows

def run(start,count,jobs,out):
    out.mkdir(parents=True,exist_ok=True)
    with mp.Pool(jobs) as pool:
        blocks = pool.map(evaluate,range(start,start+count),chunksize=1)
    write_csv(out/'control.csv',[x for block,_ in blocks for x in block])
    write_csv(out/'constraint.csv',[x for _,block in blocks for x in block])

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--jobs',type=int,default=1)
    cli.add_argument('--seeds',type=int,default=50)
    cli.add_argument('--out',type=Path,default=Path('rerun'))
    args=cli.parse_args()
    run(50,args.seeds,args.jobs,args.out)
