"""Merge budget3 parts, add Wilson intervals and paired (McNemar) tests."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import binom
R = Path(__file__).resolve().parent / 'results'


def merge(K):
    parts = [R / f'budget3_K{K}_a.json', R / f'budget3_K{K}_b.json']
    if all(p.exists() for p in parts):
        a, b = [json.load(open(p)) for p in parts]
        flags = {k: a['flags'][k] + b['flags'].get(k, '') for k in a['flags']}
        pg = {k: a['pg'][k] + b['pg'].get(k, []) for k in a['pg']}
        d = {'K': K, 'EbN0': 3.0, 'n_fail': a['n_fail'] + b['n_fail'], 'flags': flags, 'pg': pg,
             'counts': {k: v.count('1') for k, v in flags.items()}, 'frames_approx': a['frames_approx']}
    else:
        d = json.load(open(R / f'budget3_K{K}.json'))
    json.dump(d, open(R / f'budget3m_K{K}.json', 'w'))
    return d


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar(fa, fb):
    a = np.frombuffer(fa.encode(), np.uint8) - 48; b = np.frombuffer(fb.encode(), np.uint8) - 48
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    m = n10 + n01
    p = 1.0 if m == 0 else min(1.0, 2 * binom.cdf(min(n10, n01), m, 0.5))
    return n10, n01, p


if __name__ == '__main__':
    out = {}
    for K in (12, 16, 20):
        try:
            d = merge(K)
        except FileNotFoundError:
            continue
        n = d['n_fail']; c = d['counts']; f = d['flags']
        res = {'n': n, 'rates': {k: [v / n, *wilson(v, n)] for k, v in c.items()}, 'tests': {}}
        pairs = [('WS4_32', 'BEAM_33'), ('LR6_32', 'BEAM_33'), ('WS4_32', 'PRIL_33'), ('LR6_32', 'PRIL_33'),
                 ('WS4_16', 'BEAM_17'), ('WS4_16', 'PRIL_17'), ('LR6_16', 'BEAM_17'), ('LR6_8', 'BEAM_9'),
                 ('WS4_64', 'BEAM_65'), ('WS4_64', 'OSD2'), ('WS4_32', 'OSD2'), ('LR6_32', 'OSD2'),
                 ('WS4_32', 'MH_33'), ('WS4_32', 'CE_33'), ('WS4_32', 'PRI_32'), ('WS2_32', 'PRI_32'),
                 ('LR8_32', 'BEAM_33'), ('LR8_16', 'BEAM_17'), ('WS4_16', 'OSD1'), ('LR6_16', 'OSD1')]
        for A, B in pairs:
            if A in f and B in f:
                res['tests'][f'{A}|{B}'] = mcnemar(f[A], f[B])
        out[str(K)] = res
        print('K', K, 'n', n)
        for k in ('OSD1', 'OSD2', 'OSD3', 'EXH', 'PRIL_17', 'PRIL_33', 'BEAM_9', 'BEAM_17', 'BEAM_33', 'BEAM_65', 'MH_33', 'CE_33', 'PRI_32',
                  'WS2_32', 'WS4_16', 'WS4_32', 'WS4_64', 'LR6_8', 'LR6_16', 'LR6_32', 'LR8_16', 'LR8_32'):
            if k in res['rates']:
                r = res['rates'][k]; print(f'  {k:8s} {r[0]:.3f} [{r[1]:.3f},{r[2]:.3f}]')
        for k, v in res['tests'].items():
            print('  test', k, 'A-only err', v[0], 'B-only err', v[1], 'p=%.3g' % v[2])
    json.dump(out, open(R / 'stats_rev.json', 'w'), indent=1)
