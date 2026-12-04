"""Hardware-aware study with Qiskit fake IBM backends.
python hw.py check            -> circuit == statevector model (noiseless)
python hw.py resources        -> transpiled 2q-gate counts / depth (FakeTorino, FakeFez)
python hw.py noisy K          -> device-noise decoding on BP failures (FakeTorino noise model)
"""
import sys, json, time
import numpy as np
from core2 import *
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeTorino, FakeFez

RES = HERE / 'results'
EPS = 0.15
ANG = json.load(open(RES / 'angles_ccsds128_K12.json'))['angles']


def build(I, gam, bet, ws=True, measure=True):
    K = I.K
    terms = I.terms()
    sd = np.sqrt(sum(w * w for w in terms.values()))
    labels, coeffs = [], []
    for s, w in terms.items():
        lab = ['I'] * K
        for q in s:
            lab[K - 1 - q] = 'Z'
        labels.append(''.join(lab)); coeffs.append(w / sd)
    Hn = SparsePauliOp(labels, coeffs)
    qc = QuantumCircuit(K)
    if ws:
        c = np.clip(I.pflip, EPS, 1 - EPS); th = 2 * np.arcsin(np.sqrt(c))
        for q in range(K):
            qc.ry(th[q], q)
    else:
        qc.h(range(K))
    for g, b in zip(gam, bet):
        qc.append(PauliEvolutionGate(Hn, time=g), range(K))
        for q in range(K):
            if ws:
                qc.ry(-th[q], q); qc.rz(-2 * b, q); qc.ry(th[q], q)
            else:
                qc.rx(2 * b, q)
    if measure:
        qc.measure_all()
    return qc


def failures(code, db, n, seed):
    rng = np.random.default_rng(seed); out = []
    while len(out) < n:
        llr = channel(code, db, 20000, rng)
        h, _, conv, _, pa = bp_batch(code, llr, 50)
        out += [(llr[f], pa[f]) for f in np.flatnonzero(~conv)]
    return out[:n]


def check():
    code = load_code2('ccsds128')
    for l, pa in failures(code, 3.0, 5, 1):
        I = FastInstance(code, l, pa, 8)
        for ws, key in ((True, 'WS2'), (False, 'STD1')):
            g, b = ANG[key]
            qc = build(I, g, b, ws=ws, measure=False)
            pq = Statevector(qc).probabilities()
            pm = ws_probs(I, g, b) if ws else std_probs(I, g, b)
            assert np.allclose(pq, pm, atol=1e-9), np.abs(pq - pm).max()
    print('Qiskit circuit == statevector model: PASS')


def resources():
    code = load_code2('ccsds128')
    fails = failures(code, 3.0, 20, 2)
    out = {}
    for B in (FakeTorino(), FakeFez()):
        for K in (6, 8, 10, 12):
            for p in (1, 2):
                g, b = ANG[f'WS{p}']
                rows = []
                for l, pa in fails:
                    I = FastInstance(code, l, pa, K)
                    qc = build(I, g, b)
                    t = transpile(qc, backend=B, optimization_level=3, seed_transpiler=11)
                    ops = t.count_ops()
                    two = ops.get('cz', 0) + ops.get('ecr', 0)
                    # logical (all-to-all) count for comparison
                    tl = transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=3, seed_transpiler=11)
                    rows.append((two, t.depth(), tl.count_ops().get('cx', 0), tl.depth(), len(I.terms())))
                R = np.array(rows, float)
                out[f'{B.name}_K{K}_p{p}'] = dict(zip(['twoq_routed', 'depth_routed', 'cx_alltoall', 'depth_alltoall', 'terms'], R.mean(0).tolist()))
                print(B.name, K, p, np.round(R.mean(0), 1), flush=True)
    json.dump(out, open(RES / 'hw_resources.json', 'w'), indent=1)


def noisy(K, n=200, S=32, start=0, tag=''):
    code = load_code2('ccsds128')
    fails = failures(code, 3.0, n, 3)[start:]
    B = FakeTorino()
    sim = AerSimulator.from_backend(B, seed_simulator=5)
    qrng = np.random.default_rng(4)
    cnt = {}; pg = {}
    t0 = time.time()
    for i, (l, pa) in enumerate(fails):
        I = FastInstance(code, l, pa, K)
        jstar = int(np.argmin(I.C))
        o1 = osd_set(K, 1)
        cnt['OSD1'] = cnt.get('OSD1', 0) + int(I.is_error(o1[np.argmin(I.C[o1])]))
        cnt['EXH'] = cnt.get('EXH', 0) + int(I.is_error(jstar))
        lp = log_prior(I.pflip, EPS); pr0 = np.exp(lp); pr0 /= pr0.sum()
        d = np.r_[0, qrng.choice(len(pr0), S, p=pr0)]
        cnt['PRI'] = cnt.get('PRI', 0) + int(I.is_error(d[np.argmin(I.C[d])]))
        for key, ws in (('WS1', True), ('WS2', True), ('STD1', False)):
            g, b = ANG[key]
            # noiseless reference
            pm = ws_probs(I, g, b) if ws else std_probs(I, g, b)
            d = np.r_[0, qrng.choice(len(pm), S, p=pm)]
            cnt[key + '_ideal'] = cnt.get(key + '_ideal', 0) + int(I.is_error(d[np.argmin(I.C[d])]))
            # device noise: S shots for decoding, 1024 shots for the ground-state probability
            t = transpile(build(I, g, b, ws=ws), backend=B, optimization_level=3, seed_transpiler=11)
            counts = sim.run(t, shots=1024).result().get_counts()
            keys = np.array([int(k.replace(' ', ''), 2) for k in counts]); vals = np.array(list(counts.values()), float)
            pg[key + '_dev'] = pg.get(key + '_dev', 0) + vals[keys == jstar].sum() / 1024
            pg[key + '_ideal'] = pg.get(key + '_ideal', 0) + pm[jstar]
            samp = np.repeat(keys, vals.astype(int)); qrng.shuffle(samp)
            d = np.r_[0, samp[:S]]
            cnt[key + '_dev'] = cnt.get(key + '_dev', 0) + int(I.is_error(d[np.argmin(I.C[d])]))
        if (i + 1) % 25 == 0:
            print(i + 1, {k: round(v / (i + 1), 3) for k, v in cnt.items()}, f'{time.time()-t0:.0f}s', flush=True)
            json.dump({'K': K, 'n': i + 1, 'S': S, 'backend': B.name, 'counts': cnt,
                       'p_ground_mean': {k: v / (i + 1) for k, v in pg.items()}}, open(RES / f'hw_noisy_K{K}{tag}.json', 'w'), indent=1)
    res = {'K': K, 'n': len(fails), 'S': S, 'backend': B.name, 'counts': cnt, 'p_ground_mean': {k: v / n for k, v in pg.items()}}
    json.dump(res, open(RES / f'hw_noisy_K{K}{tag}.json', 'w'), indent=1)
    print(res)


if __name__ == '__main__':
    if sys.argv[1] == 'noisy2':
        noisy(int(sys.argv[2]), n=200, start=100, tag='_part2')
    else:
        {'check': check, 'resources': resources}.get(sys.argv[1], lambda: noisy(int(sys.argv[2])))()
