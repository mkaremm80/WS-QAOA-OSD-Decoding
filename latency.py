"""Scheduled duration of the transpiled WS-QAOA circuit on the FakeTorino model
(ASAP schedule, including measurement; reset and repetition delay not included).
python latency.py -> results/latency_check.json  (compare with results/latency_estimate.json)"""
import json, numpy as np
from qiskit import transpile
from qiskit_ibm_runtime.fake_provider import FakeTorino
from core2 import *
from hw import build, failures, ANG
B = FakeTorino(); dt = B.target.dt
code = load_code2('ccsds128')
out = {}
for K, keys in ((8, ('WS1', 'WS2')), (12, ('WS1',))):
    for key in keys:
        ds = []
        for l, pa in failures(code, 3.0, 5, 2):
            I = FastInstance(code, l, pa, K)
            g, b = ANG[key]
            t = transpile(build(I, g, b), backend=B, optimization_level=3, seed_transpiler=11, scheduling_method='asap')
            ds.append(t.estimate_duration(B.target, unit='s') * 1e6)
        out[f'K{K}_p{key[-1]}_us'] = round(float(np.mean(ds)), 1)
        print(K, key, out[f'K{K}_p{key[-1]}_us'], flush=True)
json.dump(out, open(HERE / 'results' / 'latency_check.json', 'w'), indent=1)
