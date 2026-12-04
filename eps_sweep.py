"""Sensitivity to the warm-start clipping epsilon (p=2 WS-QAOA retrained for each epsilon)."""
import json, numpy as np
from scipy.optimize import minimize
from core2 import *
code = load_code2('ccsds128')
def collect(n, seed, db=3.0, nonzero=True):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        llr = channel(code, db, 4000, rng); h, _, conv, _, pa = bp_batch(code, llr, 50)
        for f in np.flatnonzero(~conv):
            I = FastInstance(code, llr[f], pa[f], 12)
            if (not nonzero) or np.argmin(I.C) != 0:
                out.append(I)
    return out[:n]
train = collect(150, 101); test = collect(1000, 939, nonzero=False)
a2 = json.load(open('results/angles2_ccsds128.json')); x0 = np.r_[a2['K12_WS2'][0], a2['K12_WS2'][1]]
res = {}
for eps in (0.02, 0.05, 0.10, 0.15, 0.20, 0.25):
    obj = lambda x: -np.mean([np.log(p_ground(I, ws_probs(I, x[:2], x[2:], eps)) + 1e-6) for I in train])
    r = minimize(obj, x0, method='Nelder-Mead', options={'maxiter': 800, 'xatol': 1e-4, 'fatol': 1e-5})
    qr = np.random.default_rng(3); errs = []; pst = []
    for I in test:
        pr = ws_probs(I, r.x[:2], r.x[2:], eps); j = int(np.argmin(I.C))
        d = np.r_[0, qr.choice(len(pr), 32, p=pr)]; errs.append(I.is_error(d[np.argmin(I.C[d])]))
        if j != 0: pst.append(pr[j])
    res[str(eps)] = {'angles': list(map(float, r.x)), 'train_obj': float(-r.fun), 'resid_S32': float(np.mean(errs)), 'median_pstar': float(np.median(pst)), 'n_test': len(test)}
    print(eps, res[str(eps)], flush=True)
o1 = osd_set(12, 1); res['OSD1'] = float(np.mean([I.is_error(o1[np.argmin(I.C[o1])]) for I in test]))
res['EXH'] = float(np.mean([I.is_error(int(np.argmin(I.C))) for I in test]))
json.dump(res, open('results/eps_sweep.json', 'w'), indent=1); print(res['OSD1'], res['EXH'])
