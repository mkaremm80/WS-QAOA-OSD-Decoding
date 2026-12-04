"""Revision 3: run the two added classical baselines (best-first, SA) on exactly
the same BP failures as budget3 (seed 77), and store per-frame flags.
python add_baselines.py K  -> results/budget3x_K{K}.json"""
import sys, json, time, numpy as np
from core2 import *
from exp2 import failures, LS
from classical2 import bf_search, sa_search
K = int(sys.argv[1])
ref = json.load(open(f'results/budget3m_K{K}.json'))
n = ref['n_fail']
code = load_code2('ccsds128')
fails, _ = failures(code, 3.0, n, 77)
crng = np.random.default_rng(7000 + K)
flags = {}; t0 = time.time()
o1 = osd_set(K, 1)
for i, (l, pa) in enumerate(fails):
    I = FastInstance(code, l, pa, K)
    o = {'OSD1chk': I.is_error(o1[np.argmin(I.C[o1])])}
    for L in LS:
        o[f'BF_{L}'] = I.is_error(bf_search(I, L, mu=0.5))
        o[f'SA_{L}'] = I.is_error(sa_search(I, L, crng, R=2, t0=0.1, p2=0.0))
    for k, v in o.items():
        flags[k] = flags.get(k, '') + ('1' if v else '0')
    if (i + 1) % 200 == 0:
        print(K, i + 1, f'{time.time()-t0:.0f}s', flush=True)
assert flags['OSD1chk'] == ref['flags']['OSD1'], 'frames differ from budget3'
print('frames match budget3', K)
json.dump({'K': K, 'n_fail': n, 'flags': flags, 'counts': {k: v.count('1') for k, v in flags.items()}},
          open(f'results/budget3x_K{K}.json', 'w'))
print({k: round(v.count('1') / n, 3) for k, v in flags.items()})
