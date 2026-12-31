"""Mutual learning among experience networks. Python 3.10+, NumPy only.
Run 'python mutual.py --help' for options. See README.md for the protocol.
"""
import argparse
import csv
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
from experiment import D, K, N, H, STEPS, LR, widths, world, mv, train as train_baseline

# One output head per command occurrence. A two-command experience shares its
# hidden layer between its two heads. No network is shared across experiences.
S = K + 2 * (N - K)
OWNER = np.r_[np.arange(K), np.repeat(np.arange(K, N), 2)]
FIRST = np.r_[np.arange(K), np.arange(K, S, 2)]
SECOND = np.arange(K + 1, S, 2)
MODES = ('mutual', 'blocked', 'equal', 'private', 'shuffled')
ADAPT_STEPS = 12
ADAPT_LR = 0.14
ANCHOR = 0.05

def init(seed):
    data, tests, (w, _, _) = world(seed)
    commands = np.r_[np.arange(K), data[2].ravel()]
    p = [w, np.zeros((S, H, D)), np.zeros((S, S))]
    return data, tests, commands, p

def route(commands, receivers, active):
    """Sparse directed edges from a command occurrence to all matching peers."""
    r, s = np.nonzero((commands[receivers, None] == commands[None, :])
                      & active[OWNER][None, :])
    return r, s, receivers[r], OWNER[s]

def graph(commands, n, mode, active=None):
    if active is None:
        active = np.arange(N) < n
    keys = commands if mode != 'private' else np.arange(S)
    return (route(keys, FIRST[:n], active),
            route(keys, SECOND[:max(n-K, 0)], active),
            np.arange(H) < widths(n, 'full')[:, None])

def forward(p, x, edges, mask):
    """Each observer combines messages from its eligible peers and itself."""
    w, v, logits = p
    r, s, target, net = edges
    # Logits start at 0. Values are clipped in the optimizer for exp stability.
    numer = np.exp(logits[target, s])
    alpha = numer / np.bincount(r, weights=numer, minlength=len(x))[r]
    h = np.tanh(mv(w[net], x[r])) * mask[net]
    delta = np.einsum('bhd,bh->bd', v[s], h)
    combined = np.zeros_like(x)
    np.add.at(combined, r, alpha[:, None] * delta)
    return x + combined, (edges, x, h, delta, combined, alpha)

def reverse(p, g, cache, grad, mode, mask):
    """Differentiate the receiver's loss through gates, heads and hidden units."""
    w, v, _ = p
    (r, s, target, net), x, h, delta, combined, alpha = cache
    d = alpha[:, None] * grad[r]
    if mode in ('mutual', 'blocked', 'shuffled'):
        # Each edge index occurs once in its stage.
        g[2][target, s] += np.sum(d * (delta - combined[r]), axis=1)
    dh = mv(v[s], d) * (1 - h*h) * mask[net]
    dx = grad.copy()
    np.add.at(dx, r, np.einsum('bhd,bh->bd', w[net], dh))
    if mode in ('blocked','equal_blocked'):
        # Peers can send values and input derivatives. Their internal weights
        # receive gradients only from their own recorded endpoint.
        allow = (s == target)[:, None]
        d = d * allow
        dh = dh * allow
    np.add.at(g[1], s, h[:, :, None] * d[:, None, :])
    np.add.at(g[0], net, dh[:, :, None] * x[r, None, :])
    return dx

def objective(p, data, graph_data, n, mode='mutual', selected=None):
    x, y, _ = data
    first, second, mask = graph_data
    mid, ca = forward(p, x[:n], first, mask)
    pred = mid.copy()
    if n > K:
        pred[K:], cb = forward(p, mid[K:], second, mask)
    err = pred - y[:n]
    if selected is not None:
        err[~selected[:n]] = 0.
    loss = .5 * np.sum(err**2)
    grads = [np.zeros_like(a) for a in p]
    if n > K:
        err[K:] = reverse(p, grads, cb, err[K:], mode, mask)
    reverse(p, grads, ca, err, mode, mask)
    return loss, grads

def fit(seed, mode):
    data, tests, commands, p = init(seed)
    # The shuffled control keeps six groups of nine, but misassigns the peers.
    keys = commands if mode != 'shuffled' else np.random.default_rng(seed+1701).permutation(commands)
    m = [np.zeros_like(a) for a in p]
    v = [np.zeros_like(a) for a in p]
    for n in range(1, N+1):
        net = graph(keys, n, mode)
        for step in range(STEPS):
            _, g = objective(p, data, net, n, mode)
            t = (n-1)*STEPS + step + 1
            rate = LR * math.sqrt(1-.999**t) / (1-.9**t)
            for par, mean, var, grad in zip(p, m, v, g):
                mean *= .9
                mean += .1 * grad
                var *= .999
                var += .001 * grad**2
                par -= rate * mean / (np.sqrt(var) + 1e-8)
            np.clip(p[2], -10, 10, out=p[2])
    return p, data, tests, commands, net

# At test time each eligible peer proposes a displacement for the same input.
# The vote is equal so a gate cannot hide disagreement by silencing a peer.
def proposals(p, commands, key, x):
    slots = np.flatnonzero(commands == key)
    nets = OWNER[slots]
    mask = np.arange(H) < widths(N, 'full')[nets, None]
    h = np.tanh(np.einsum('nhd,...d->n...h', p[0][nets], x)) * (
        mask if x.ndim == 1 else mask[:,None,:])
    delta = np.einsum('nhd,n...h->n...d', p[1][slots], h)
    mean = delta.mean(axis=0)
    return x + mean, (slots, nets, mask, x, h, delta - mean)

def agreement(p, commands, pair, x):
    """Differentiate both stages of a new query without a target or simulator."""
    mid, c1 = proposals(p, commands, pair[0], x)
    end, c2 = proposals(p, commands, pair[1], mid)
    g = [np.zeros_like(a) for a in p]
    cost = 0.
    dx = np.zeros(D)
    for slots, nets, mask, start, h, diff in (c2, c1):
        cost += .5 * np.sum(diff**2)
        d = diff + dx[None,:] / len(slots)
        dh = mv(p[1][slots], d) * (1 - h*h) * mask
        np.add.at(g[1], slots, h[:,:,None] * d[:,None,:])
        np.add.at(g[0], nets, dh[:,:,None] * start[None,None,:])
        dx += np.einsum('nhd,nh->d', p[0][nets], dh)
    return end, cost, g

def constraint(p, commands, pair, x):
    """Penalize norm changes in collective predictions at both stages.
    The experimenter supplies this hypothesis. check_lengths tests it on memory.
    """
    mid, c1 = proposals(p, commands, pair[0], x)
    end, c2 = proposals(p, commands, pair[1], mid)
    g = [np.zeros_like(a) for a in p]
    cost = 0.
    dx = np.zeros(D)
    radius = np.linalg.norm(x)
    for value, (slots, nets, mask, start, h, _) in ((end,c2),(mid,c1)):
        length = np.linalg.norm(value)
        cost += .5 * (length-radius)**2
        dx += (length-radius) * value / max(length,1e-12)
        d = np.broadcast_to(dx / len(slots),(len(slots),D))
        dh = mv(p[1][slots], d) * (1 - h*h) * mask
        np.add.at(g[1], slots, h[:,:,None] * d[:,None,:])
        np.add.at(g[0], nets, dh[:,:,None] * start[None,None,:])
        dx += np.einsum('nhd,nh->d', p[0][nets], dh)
    return end, cost, g

def check_lengths(data):
    x,y,_ = data
    return np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1),rtol=0,atol=1e-8)

def adapt(p, data, commands, pair, x, criterion, training='mutual'):
    """One query, fresh temporary parameters. No labels for the query."""
    local = [a.copy() for a in p]
    active = np.zeros(N, dtype=bool)
    active[OWNER[np.isin(commands, pair)]] = True
    edges = graph(commands, N, 'mutual')
    # Replay uses full learned context, but inactive networks stay read-only.
    # Use the same local replay and anchored weight updates in both arms.
    for _ in range(ADAPT_STEPS):
        _, g = objective(local, data, edges, N, mode=training, selected=active)
        if criterion in ('consensus','constraint'):
            function = agreement if criterion == 'consensus' else constraint
            _, _, dg = function(local, commands, pair, x)
            for a,b in zip(g, dg):
                a += b
        for par, original, grad, allowed in zip(local, p, g, (active, active[OWNER], active[OWNER])):
            grad += ANCHOR * (par - original)
            par[allowed] -= ADAPT_LR * grad[allowed]
    return local

def predict(p, commands, pair, x):
    mid, c1 = proposals(p, commands, pair[0], x)
    end, c2 = proposals(p, commands, pair[1], mid)
    spread = .5 * sum(np.mean(np.sum(c[-1]**2, axis=-1), axis=0) for c in (c1,c2))
    return end, spread

def measure(seed, mode):
    p, data, (rot, held, T), commands, net = fit(seed, mode)
    train_loss = objective(p, data, net, N, mode)[0]
    d = np.array([proposals(p, commands, i, T)[0] - mv(rot[i],T) for i in range(K)])
    single = np.sqrt(np.mean(np.sum(d**2, axis=-1)))
    errors = []
    for pair in held:
        end, _ = predict(p, commands, pair, T)
        errors.extend(np.linalg.norm(end - mv(rot[pair[1]],mv(rot[pair[0]],T)), axis=-1))
    return dict(seed=seed,mode=mode,train_rmse=np.sqrt(2*train_loss/N),single_rmse=single,
                test_rmse=np.sqrt(np.mean(np.square(errors))), hit=np.mean(np.array(errors)<=.2))

def baseline(seed):
    r = train_baseline(seed,'shared')[0][-1]
    return dict(seed=seed,mode='six_shared',train_rmse=r['training_rmse'],
                single_rmse=r['single_rmse'],test_rmse=r['unseen_rmse'],hit=r['unseen_hit'])

def trials(seed, queries, training='mutual'):
    p, data, (rot, held, T), commands, net = fit(seed, training)
    rows = []
    original = [a.copy() for a in p]
    for i,pair in enumerate(held):
        for j,x in enumerate(T[:queries]):
            for mode in ('frozen','replay','consensus'):
                local = p if mode == 'frozen' else adapt(p, data, commands, pair, x, mode, training)
                end, spread = predict(local, commands, pair, x)
                # Only the scorer below can see the correct endpoint.
                target = mv(rot[pair[1]], mv(rot[pair[0]], x))
                recall = np.sqrt(2*objective(local, data, net, N)[0]/N)
                rows.append(dict(seed=seed,training=training,pair=i,first=pair[0],second=pair[1],point=j,mode=mode,
                                 error=np.linalg.norm(end-target),spread=np.sqrt(spread),recall_rmse=recall))
    assert all(np.array_equal(a,b) for a,b in zip(p,original))
    return rows

def per_seed(args):
    seed, queries = args
    a = [measure(seed,m) for m in MODES] + [baseline(seed)]
    b = trials(seed,queries) + trials(seed,queries,'equal')
    return a,b

def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(count, jobs, queries, out):
    out.mkdir(parents=True,exist_ok=True)
    with mp.Pool(jobs) as pool:
        blocks = pool.map(per_seed, [(s,queries) for s in range(count)], chunksize=1)
    write_csv(out/'training.csv', [r for a,b in blocks for r in a])
    write_csv(out/'inference.csv', [r for a,b in blocks for r in b])

def check():
    """Verify peer-to-peer credit assignment, reverse propagation and isolation."""
    data, (_, held, T), cmd, p = init(7)
    net = graph(cmd, N, 'mutual')
    rng = np.random.default_rng(4)
    p[1][:] = rng.normal(0, .12, p[1].shape) * net[2][OWNER,:,None]
    p[2][:] = rng.normal(0, .1, p[2].shape)
    # Choose two sequence experiences sharing one command and a third that
    # shares neither. Perturb the loss source, with other losses excluded.
    a = K
    pair = lambda i: set(cmd[OWNER==i])
    b = next(i for i in range(K+1,N) if len(pair(i)&pair(a))==1)
    c = next(i for i in range(K+1,N) if not pair(i)&(pair(a)|pair(b)))
    print('Experiences A, B, C', [(i,cmd[OWNER==i].tolist()) for i in (a,b,c)])
    for source,dest in [(a,b),(b,a)]:
        selected = np.arange(N)==source
        _,g = objective(p,data,net,N,selected=selected)
        _,blocked = objective(p,data,net,N,'blocked',selected)
        def internal(q,i):
            return np.array([np.linalg.norm(q[0][i]), np.linalg.norm(q[1][OWNER==i])])
        print('Loss',source,'to',dest,'hidden and output gradient norms',internal(g,dest),
              'to unrelated C',internal(g,c))
        assert (internal(g,dest)>1e-8).all() and not internal(g,c).any()
        assert (internal(g,source)>1e-8).all() and not internal(blocked,dest).any()
        assert np.linalg.norm(g[2][OWNER==source]) > 1e-8
    def finite_difference(fn):
        _,g=fn()
        discrepancies=[]
        for param,grad in zip(p,g):
            # 10 directions per parameter array, including unused coordinates.
            for _ in range(10):
                vec=rng.normal(size=param.shape)
                vec/=np.linalg.norm(vec)
                saved=param.copy()
                param[:]=saved+1e-5*vec
                plus=fn()[0]
                param[:]=saved-1e-5*vec
                minus=fn()[0]
                param[:]=saved
                discrepancies.append(abs((plus-minus)/2e-5-np.sum(vec*grad)))
        assert max(discrepancies)<1e-7
        print('Max error across 30 directional derivatives',max(discrepancies))
    finite_difference(lambda:objective(p,data,net,N))
    finite_difference(lambda:agreement(p,cmd,held[0],T[0])[1:])
    finite_difference(lambda:constraint(p,cmd,held[0],T[0])[1:])
    assert set(map(tuple,data[2])).isdisjoint(map(tuple,held))
    active = np.zeros(N,dtype=bool)
    active[OWNER[np.isin(cmd,held[0])]]=True
    saved = [q.copy() for q in p]
    local = adapt(p,data,cmd,held[0],T[0],'consensus')
    for par,adapted,original,use in zip(p,local,saved,(active,active[OWNER],active[OWNER])):
        assert np.array_equal(par,original)
        assert np.array_equal(adapted[~use],original[~use])
        assert np.linalg.norm(adapted[use]-original[use]) > 0
    print('Gradient, split and isolation checks passed.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds',type=int,default=50)
    cli.add_argument('--jobs',type=int,default=1)
    cli.add_argument('--queries',type=int,default=4,help='fresh starts per held-out pair for adaptation')
    cli.add_argument('--out',type=Path,default=Path('rerun'))
    cli.add_argument('--check-only',action='store_true')
    args=cli.parse_args()
    if args.seeds<1 or args.jobs<1 or not (1<=args.queries<=128): cli.error('Invalid run size')
    check()
    if not args.check_only:run(args.seeds,args.jobs,args.queries,args.out)
