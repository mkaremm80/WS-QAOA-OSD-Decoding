"""Tune the two added classical baselines on the same 300 TRAINING frames as
tune_classical.py (CCSDS, 3 dB, K=12, seed 101)."""
import json, numpy as np
from core2 import *
from classical2 import bf_search, sa_search
code = load_code2('ccsds128')
rng = np.random.default_rng(101); insts = []
while len(insts) < 300:
    llr = channel(code, 3.0, 4000, rng)
    h, _, conv, _, pa = bp_batch(code, llr, 50)
    insts += [FastInstance(code, llr[f], pa[f], 12) for f in np.flatnonzero(~conv)]
insts = insts[:300]
res = {}
for L in (17, 33):
    for mu in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
        res[f'BF mu={mu} L={L}'] = np.mean([I.is_error(bf_search(I, L, mu)) for I in insts])
    for R in (1, 2, 4):
        for t0 in (0.1, 0.3, 1.0):
            for p2 in (0.0, 0.3):
                r = np.random.default_rng(1)
                res[f'SA R={R} t0={t0} p2={p2} L={L}'] = np.mean([I.is_error(sa_search(I, L, r, R, t0, p2)) for I in insts])
res['EXH'] = np.mean([I.is_error(int(np.argmin(I.C))) for I in insts])
for k, v in res.items(): print(k, round(v, 4))
json.dump({k: float(v) for k, v in res.items()}, open('results/tune_classical2.json', 'w'), indent=1)
