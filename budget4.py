"""Revision 3: equal-budget comparison with per-frame flags at other SNRs and
for other codes (K=12).  python budget4.py code dB n seed -> results/budget4_{code}_{dB}.json"""
import sys, json, time, numpy as np
from core2 import *
from exp2 import failures, decode, load_ang
from classical import mh_search, beam_search, ce_search
from classical2 import bf_search, sa_search
code_name, db, n, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
K = 12
code = load_code2(code_name); ang = load_ang()
fails, frames = failures(code, db, n, seed)
qrng = np.random.default_rng(seed + 1); crng = np.random.default_rng(seed + 2)
methods = ['OSD0', 'OSD1', 'OSD2', 'EXH'] + [f'PRIL_{L}' for L in (17, 33, 65)]
methods += [f'{m}_{S}' for m in ('PRI', 'WS2', 'WS4', 'LR6') for S in (16, 32, 64)]
flags = {}; t0 = time.time()
for i, (l, pa) in enumerate(fails):
    I = FastInstance(code, l, pa, K)
    o = decode(I, methods, ang, qrng)
    for L in (17, 33, 65):
        o[f'BEAM_{L}'] = I.is_error(beam_search(I, L, B=2))
        o[f'BF_{L}'] = I.is_error(bf_search(I, L, mu=0.5))
        o[f'MH_{L}'] = I.is_error(mh_search(I, L, crng, tau=0.1))
        o[f'CE_{L}'] = I.is_error(ce_search(I, L, crng, iters=4, rho=0.3))
        o[f'SA_{L}'] = I.is_error(sa_search(I, L, crng, R=2, t0=0.1, p2=0.0))
    for k, v in o.items():
        if k in ('jstar_weight',):
            continue
        flags[k] = flags.get(k, '') + ('1' if v else '0')
    if (i + 1) % 200 == 0:
        print(code_name, db, i + 1, f'{time.time()-t0:.0f}s', flush=True)
json.dump({'code': code_name, 'EbN0': db, 'K': K, 'n_fail': n, 'frames_approx': frames, 'flags': flags,
           'counts': {k: v.count('1') for k, v in flags.items()}},
          open(f'results/budget4_{code_name}_{db}.json', 'w'))
print({k: round(v.count('1') / n, 3) for k, v in flags.items()})
