"""Revision 3: train WS-QAOA p=2 on BP failures drawn WITHOUT the condition
'exhaustive optimum != OSD-0', and compare it with the paper angles on the
robustness test frames (paired). -> results/train_all.json"""
import json, numpy as np
from scipy.optimize import minimize
from core2 import *
from train2 import obj_factory
from exp2 import failures
code = load_code2('ccsds128'); EPS = 0.15
rng = np.random.default_rng(606); insts = []
while len(insts) < 150:
    llr = channel(code, 3.0, 4000, rng)
    h, _, conv, _, pa = bp_batch(code, llr, 50)
    insts += [FastInstance(code, llr[f], pa[f], 12) for f in np.flatnonzero(~conv)]
insts = insts[:150]
frac = np.mean([np.argmin(I.C) == 0 for I in insts])
a2 = json.load(open('results/angles2_ccsds128.json'))
x0 = np.r_[a2['K12_WS2'][0], a2['K12_WS2'][1]]
r = minimize(obj_factory(insts), x0, method='Nelder-Mead', options={'maxiter': 1200, 'xatol': 1e-4, 'fatol': 1e-5})
print('trained on all failures', r.x, 'opt=OSD0 fraction', frac, flush=True)
out = {'angles_all': list(map(float, r.x)), 'angles_paper': list(map(float, x0)), 'frac_optimum_osd0_train': float(frac), 'eval': {}}
from stats_rev import mcnemar
for db in (2.5, 3.0, 3.5):
    fails, _ = failures(code, db, 1000, 909 + int(10 * db))
    insts_t = [FastInstance(code, l, pa, 12) for l, pa in fails]
    fl = {}
    for name, x in (('paper', x0), ('all', r.x)):
        q = np.random.default_rng(11)
        s = ''
        for I in insts_t:
            pr = ws_probs(I, x[:2], x[2:], EPS)
            d = np.r_[0, q.choice(len(pr), 32, p=pr)]
            s += '1' if I.is_error(d[np.argmin(I.C[d])]) else '0'
        fl[name] = s
    t = mcnemar(fl['paper'], fl['all'])
    out['eval'][str(db)] = {'paper': fl['paper'].count('1') / 1000, 'all': fl['all'].count('1') / 1000, 'mcnemar': t}
    print(db, out['eval'][str(db)], flush=True)
json.dump(out, open('results/train_all.json', 'w'), indent=1)
