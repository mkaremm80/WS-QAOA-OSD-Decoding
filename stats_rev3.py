"""Revision 3 statistics: paired tests for the added baselines (3 dB, K=12/16/20)
and for the other-SNR / other-code runs. -> results/stats_rev3.json"""
import json, numpy as np
from stats_rev import mcnemar, wilson
R = 'results/'
out = {'3dB': {}, 'other': {}}
for K in (12, 16, 20):
    a = json.load(open(R + f'budget3m_K{K}.json')); b = json.load(open(R + f'budget3x_K{K}.json'))
    f = dict(a['flags']); f.update({k: v for k, v in b['flags'].items() if k != 'OSD1chk'})
    n = a['n_fail']
    rates = {k: f[k].count('1') / n for k in f if k[:2] in ('BF', 'SA')}
    tests = {}
    for A in ('WS4_32', 'LR6_32', 'WS4_16', 'WS4_64'):
        for B in ('BF_33', 'SA_33', 'BF_17', 'BF_65', 'BEAM_33', 'PRIL_33'):
            tests[f'{A}|{B}'] = mcnemar(f[A], f[B])
    out['3dB'][K] = {'n': n, 'rates': rates, 'tests': tests}
    print(K, {k: round(v, 3) for k, v in rates.items()})
    for k, v in tests.items(): print('  ', k, v)
import glob
for fn in sorted(glob.glob(R + 'budget4_*.json')):
    d = json.load(open(fn)); f = d['flags']; n = d['n_fail']
    rates = {k: [v.count('1') / n, *wilson(v.count('1'), n)] for k, v in f.items()}
    tests = {}
    for A in ('WS4_32', 'LR6_32', 'WS2_32', 'WS4_64', 'LR6_64'):
        for B in ('PRIL_33', 'BEAM_33', 'BF_33', 'MH_33', 'CE_33', 'SA_33', 'PRI_32', 'OSD2', 'PRIL_65', 'BEAM_65', 'BF_65'):
            tests[f'{A}|{B}'] = mcnemar(f[A], f[B])
    key = f"{d['code']}_{d['EbN0']}"
    out['other'][key] = {'n': n, 'rates': rates, 'tests': tests}
    print(key, {k: round(v[0], 3) for k, v in rates.items()})
    for k in ('WS4_32|PRIL_33', 'WS4_32|BEAM_33', 'WS4_32|BF_33', 'LR6_32|PRIL_33', 'LR6_32|BEAM_33', 'WS4_32|OSD2', 'LR6_32|OSD2', 'WS4_64|OSD2', 'WS2_32|PRI_32'):
        print('  ', k, tests[k])
json.dump(out, open(R + 'stats_rev3.json', 'w'), indent=1)
