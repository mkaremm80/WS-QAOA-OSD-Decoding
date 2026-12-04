"""Tune the adaptive classical baselines on the TRAINING frames (CCSDS, 3 dB, K=12, seed 101), L=33."""
import json, numpy as np
from core2 import *
from classical import mh_search, beam_search, ce_search
code = load_code2('ccsds128')
rng = np.random.default_rng(101); insts = []
while len(insts) < 300:
    llr = channel(code, 3.0, 4000, rng)
    h, _, conv, _, pa = bp_batch(code, llr, 50)
    insts += [FastInstance(code, llr[f], pa[f], 12) for f in np.flatnonzero(~conv)]
insts = insts[:300]
res = {}
for L in (17, 33):
    for tau in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        r = np.random.default_rng(1); res[f'MH tau={tau} L={L}'] = np.mean([I.is_error(mh_search(I, L, r, tau)) for I in insts])
    for B in (1, 2, 3, 4, 6):
        res[f'BEAM B={B} L={L}'] = np.mean([I.is_error(beam_search(I, L, B)) for I in insts])
    for it in (2, 3, 4):
        for rho in (0.15, 0.3):
            r = np.random.default_rng(1); res[f'CE it={it} rho={rho} L={L}'] = np.mean([I.is_error(ce_search(I, L, r, it, rho)) for I in insts])
    res[f'EXH'] = np.mean([I.is_error(int(np.argmin(I.C))) for I in insts])
for k, v in res.items(): print(k, round(v, 4))
json.dump({k: float(v) for k, v in res.items()}, open('results/tune_classical.json', 'w'), indent=1)
