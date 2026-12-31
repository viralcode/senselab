"""One world, one held-out question. No correct answer is passed to the solver."""
import argparse
import numpy as np
from mutual import (fit, predict, adapt, check_lengths, mv, objective, N,
                    OWNER, check, agreement)

def demo(seed, training):
    p, data, (rot, held, points), commands, net = fit(seed, training)
    pair, x = held[0], points[0]
    print('World',seed,'with',training,'links')
    print('Start',x.round(4),'unseen sequence',pair)
    print('Recruited network IDs',np.unique(OWNER[np.isin(commands,pair)]))
    print('Network changes are temporary. No query target is used.')
    assert check_lengths(data)
    outputs={}
    for method in ('frozen','replay','consensus','constraint'):
        q = p if method=='frozen' else adapt(p,data,commands,pair,x,method,training)
        end, spread = predict(q,commands,pair,x)
        recall = np.sqrt(2*objective(q,data,net,N)[0]/N)
        outputs[method] = end
        print(f'{method:12s} answer {end.round(4)}   peer spread {np.sqrt(spread):.4f}   memory RMSE {recall:.4f}')
    actual=mv(rot[pair[1]],mv(rot[pair[0]],x))
    print('Revealing true endpoint',actual.round(4))
    for method,out in outputs.items():
        print(f'{method:12s} error {np.linalg.norm(out-actual):.5f}')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed',type=int,default=0)
    cli.add_argument('--training',choices=['mutual','equal'],default='equal')
    args=cli.parse_args()
    demo(args.seed,args.training)
