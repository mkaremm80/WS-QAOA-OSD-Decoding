"""Train deeper WS-QAOA (p = 3, 4), linear-ramp schedules, and K-specific angles.
python train2.py base    -> results/angles2_ccsds128.json (K=12, p=1..4, ramp p=4,6,8)
python train2.py k16     -> adds K=16 retrained p=1..3 (for transfer study)
"""
import sys, json, time
import numpy as np
from scipy.optimize import minimize
from core2 import *

RES = HERE / 'results'
EPS = 0.15


def collect(code, K, n, db=3.0, seed=101):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        llr = channel(code, db, 4000, rng)
        h, _, conv, _, pa = bp_batch(code, llr, 50)
        for f in np.flatnonzero(~conv):
            I = FastInstance(code, llr[f], pa[f], K)
            if np.argmin(I.C) != 0:
                out.append(I)
    return out[:n]


def obj_factory(insts):
    def obj(x):
        p = len(x) // 2
        return -np.mean([np.log(p_ground(I, ws_probs(I, x[:p], x[p:], EPS)) + 1e-6) for I in insts])
    return obj


def grow(x):
    p = len(x) // 2
    g, b = x[:p], x[p:]
    t_old = np.linspace(0, 1, p); t_new = np.linspace(0, 1, p + 1)
    return np.r_[np.interp(t_new, t_old, g), np.interp(t_new, t_old, b)]


def run(K, insts, start, pmax, tag, out):
    obj = obj_factory(insts)
    x = np.array(start)
    for p in range(len(x) // 2, pmax + 1):
        if len(x) // 2 < p:
            x = grow(x)
        t = time.time()
        r = minimize(obj, x, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-5, 'maxiter': 600 * p})
        x = r.x
        out[f'{tag}{p}'] = [list(x[:p]), list(x[p:]), float(-r.fun)]
        print(tag, 'K', K, 'p', p, np.round(x, 3), 'obj', -r.fun, f'{time.time()-t:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    code = load_code2('ccsds128')
    old = json.load(open(RES / 'angles_ccsds128_K12.json'))['angles']
    fn = RES / 'angles2_ccsds128.json'
    out = json.load(open(fn)) if fn.exists() else {}
    if sys.argv[1] == 'base':
        insts = collect(code, 12, 150)
        out['K12_WS1'] = [old['WS1'][0], old['WS1'][1], float(-obj_factory(insts)(np.r_[old['WS1'][0], old['WS1'][1]]))]
        out['K12_WS2'] = [old['WS2'][0], old['WS2'][1], float(-obj_factory(insts)(np.r_[old['WS2'][0], old['WS2'][1]]))]
        sub = {}
        run(12, insts, np.r_[old['WS2'][0], old['WS2'][1]], 4, 'K12_WS', sub)
        out.update({k: v for k, v in sub.items() if k in ('K12_WS3', 'K12_WS4')})
        # linear ramp grid
        obj = obj_factory(insts[:80])
        for p in (4, 6, 8):
            best = None
            for dg in np.linspace(0.2, 1.6, 15):
                for dbb in np.linspace(0.05, 0.8, 16):
                    g, b = ramp(p, dg, dbb)
                    v = obj(np.r_[g, b])
                    if best is None or v < best[0]:
                        best = (v, dg, dbb)
            g, b = ramp(p, best[1], best[2])
            out[f'K12_LR{p}'] = [list(g), list(b), float(-obj_factory(insts)(np.r_[g, b])), [best[1], best[2]]]
            print('ramp p', p, best, flush=True)
        json.dump(out, open(fn, 'w'), indent=1)
    elif sys.argv[1] == 'k16':
        insts = collect(code, 16, 60, seed=202)
        sub = {}
        run(16, insts, np.r_[old['WS1'][0], old['WS1'][1]], 3, 'K16_WS', sub)
        for k, v in sub.items():
            out[k] = v
        # objective of the transferred K=12 angles on the same K=16 set
        for p in (1, 2, 3, 4):
            a = out[f'K12_WS{p}']
            out[f'K16_transfer_WS{p}'] = float(-obj_factory(insts)(np.r_[a[0], a[1]]))
        json.dump(out, open(fn, 'w'), indent=1)
