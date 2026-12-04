"""Monte Carlo campaigns for the letter.  Usage:
   python sim.py train   ccsds128 12
   python sim.py snr     ccsds128 12
   python sim.py budget  ccsds128 12 3.0
   python sim.py ksweep  ccsds128 3.0
   python sim.py noise   ccsds128 12 3.0
   python sim.py snr_short wimax576 12
"""
import sys, json, time
import numpy as np
from scipy.optimize import minimize
from core import *

RES = HERE / 'results'; RES.mkdir(exist_ok=True)
EPS = 0.15          # warm-start regularisation
SHOTS = [8, 16, 32, 64, 128]


def channel(code, db, F, rng):
    sig2 = 1 / (2 * code.R * 10 ** (db / 10))
    y = 1 + np.sqrt(sig2) * rng.standard_normal((F, code.N))
    return 2 * y / sig2


def method_probs(I, ang, name):
    if name == 'UNI':
        return np.full(len(I.C), 1.0 / len(I.C))
    if name == 'PRI':
        return prior_probs(I.pflip, I.K, EPS)
    g, b = ang[name]
    if name.startswith('WS'):
        return qaoa_probs(I.C, g, b, prior=I.pflip, eps=EPS)
    return qaoa_probs(I.C, g, b)


# ------------------------------------------------------------------ training
def train(code_name, K, db=3.0, ntrain=150, seed=101):
    code = load_code(code_name)
    rng = np.random.default_rng(seed)
    insts = []
    while len(insts) < ntrain:
        llr = channel(code, db, 4000, rng)
        h, _p, conv, _, p = bp_batch(code, llr, 50)
        for f in np.flatnonzero(~conv):
            I = Instance(code, llr[f], p[f], K)
            if np.argmin(I.C) != 0:
                insts.append(I)
    insts = insts[:ntrain]
    ang = {}
    for ws in (False, True):
        G = np.linspace(0.05, 1.5, 30); B = np.linspace(-np.pi / 2, np.pi / 2, 33)
        sub = insts[:60]

        def obj(x, p):
            vals = []
            for I in sub if p == 0 else insts:
                pp = len(x) // 2
                pr = qaoa_probs(I.C, x[:pp], x[pp:], prior=I.pflip if ws else None, eps=EPS)
                vals.append(np.log(pr[int(np.argmin(I.C))] + 1e-6))
            return -np.mean(vals)
        # p = 1 grid, then local refinement on full training set
        best = min(((obj(np.array([g, b]), 0), g, b) for g in G for b in B))
        x = np.array([best[1], best[2]])
        r = minimize(obj, x, args=(1,), method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-5, 'maxiter': 400})
        x1 = r.x
        # p = 2 from interpolated p = 1
        x = np.array([x1[0] * 0.8, x1[0] * 1.1, x1[1] * 1.1, x1[1] * 0.8])
        r2 = minimize(obj, x, args=(1,), method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-5, 'maxiter': 1200})
        tag = 'WS' if ws else 'STD'
        ang[tag + '1'] = [list(x1[:1]), list(x1[1:])]
        ang[tag + '2'] = [list(r2.x[:2]), list(r2.x[2:])]
        print(tag, 'p1', x1, -r.fun, 'p2', r2.x, -r2.fun, flush=True)
    json.dump({'K': K, 'db': db, 'ntrain': ntrain, 'eps': EPS, 'angles': ang},
              open(RES / f'angles_{code_name}_K{K}.json', 'w'), indent=1)
    return ang


def load_angles(code_name, K):
    d = json.load(open(RES / f'angles_{code_name}_K{K}.json'))
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in d['angles'].items()}


# ------------------------------------------------------------------ per-frame decoding
SAMPLERS = ['UNI', 'PRI', 'STD1', 'STD2', 'WS1', 'WS2']


def decode_failed(code, llr, post, K, ang, qrng, samplers=SAMPLERS, syn_local=True, hybrid=False):
    """Returns dict method -> (error flag) for one BP-failed frame."""
    out = {}
    I = Instance(code, llr, post, K)
    C = I.C
    truth_metric = float(np.abs(llr) @ (llr < 0))

    def err(j):
        return bool(I.codeword(int(j)).any())
    out['OSD0'] = err(0)
    o1 = osd_order_set(K, 1); o2 = osd_order_set(K, 2)
    out['OSD1'] = err(o1[np.argmin(C[o1])])
    out['OSD2'] = err(o2[np.argmin(C[o2])])
    jx = int(np.argmin(C))
    out['EXH'] = err(jx)
    out['MLLB'] = out['EXH'] and C[jx] < truth_metric - 1e-9
    for m in samplers:
        pr = method_probs(I, ang, m)
        draws = qrng.choice(len(C), size=max(SHOTS), p=pr)
        for S in SHOTS:
            idx = np.r_[0, draws[:S]]
            out[f'{m}_{S}'] = err(idx[np.argmin(C[idx])])
            if hybrid and m in ('PRI', 'WS1', 'WS2'):
                idx = np.r_[o1, draws[:S]]
                out[f'H{m}_{S}'] = err(idx[np.argmin(C[idx])])
    if syn_local:
        out['SYN8'] = bool(syndrome_local_exhaustive(code, post, 8).any())
    return out


# ------------------------------------------------------------------ SNR curves
def snr_curve(code_name, K, dbs, min_err=100, max_frames=3_000_000, batch=50_000, seed=2024,
              tag='snr'):
    code = load_code(code_name)
    ang = load_angles('ccsds128', K)          # angles frozen from CCSDS training
    rng = np.random.default_rng(seed); qrng = np.random.default_rng(seed + 1)
    rows = []
    for db in dbs:
        t0 = time.time()
        cnt = {}; frames = 0; bp_err = 0; undet = 0; calls = 0
        while True:
            bsz = batch if db >= 3.0 else batch // 2
            llr = channel(code, db, bsz, rng)
            h, _p, conv, _, p = bp_batch(code, llr, 50)
            frames += bsz
            wrong_conv = conv & h.any(1)
            undet += int(wrong_conv.sum())
            fails = np.flatnonzero(~conv)
            calls += len(fails)
            bp_err += len(fails) + int(wrong_conv.sum())
            for f in fails:
                o = decode_failed(code, llr[f], p[f], K, ang, qrng)
                for k, v in o.items():
                    cnt[k] = cnt.get(k, 0) + int(v)
            best = min(cnt.get('EXH', 0), cnt.get('WS1_32', 0)) + undet
            if (best >= min_err and frames >= 20000) or frames >= max_frames:
                break
        row = {'EbN0': db, 'frames': frames, 'BP': bp_err, 'undetected_BP': undet, 'calls': calls}
        for k, v in cnt.items():
            row[k] = v + (0 if k == 'MLLB' else undet)
        rows.append(row)
        print(f"{code_name} {db} dB frames={frames} BP={bp_err/frames:.3e} EXH={row['EXH']/frames:.3e} "
              f"WS1_32={row['WS1_32']/frames:.3e} OSD2={row['OSD2']/frames:.3e} t={time.time()-t0:.0f}s", flush=True)
        json.dump(rows, open(RES / f'{tag}_{code_name}_K{K}.json', 'w'), indent=1)
    return rows


# ------------------------------------------------------------------ budget at one SNR
def budget(code_name, K, db, nfail=2000, seed=77):
    code = load_code(code_name); ang = load_angles(code_name, K)
    rng = np.random.default_rng(seed); qrng = np.random.default_rng(seed + 1)
    cnt = {}; n = 0; frames = 0
    while n < nfail:
        llr = channel(code, db, 20000, rng)
        h, _p, conv, _, p = bp_batch(code, llr, 50)
        frames += 20000
        for f in np.flatnonzero(~conv):
            o = decode_failed(code, llr[f], p[f], K, ang, qrng, syn_local=False, hybrid=True)
            for k, v in o.items():
                cnt[k] = cnt.get(k, 0) + int(v)
            n += 1
            if n >= nfail:
                break
    res = {'EbN0': db, 'K': K, 'n_fail': n, 'frames_approx': frames, 'counts': cnt}
    json.dump(res, open(RES / f'budget_{code_name}_K{K}.json', 'w'), indent=1)
    print({k: round(v / n, 4) for k, v in sorted(cnt.items())})


# ------------------------------------------------------------------ K sweep
def ksweep(code_name, db, Ks=(6, 8, 10, 12, 14, 16), nfail=1000, seed=55):
    code = load_code(code_name); ang = load_angles(code_name, 12)   # angles reused for all K
    rng = np.random.default_rng(seed)
    store = []; frames = 0
    while len(store) < nfail:
        llr = channel(code, db, 20000, rng)
        h, _p, conv, _, p = bp_batch(code, llr, 50); frames += 20000
        for f in np.flatnonzero(~conv):
            store.append((llr[f], p[f]))
    store = store[:nfail]
    out = []
    for K in Ks:
        qrng = np.random.default_rng(seed + K)
        cnt = {}
        for l, p in store:
            o = decode_failed(code, l, p, K, ang, qrng, samplers=['PRI', 'STD1', 'WS1', 'WS2'], syn_local=False)
            for k, v in o.items():
                cnt[k] = cnt.get(k, 0) + int(v)
        out.append({'K': K, 'n_fail': len(store), 'counts': cnt})
        print(K, {k: round(v / len(store), 3) for k, v in cnt.items() if k in ('OSD1', 'OSD2', 'EXH', 'WS1_32', 'WS2_32', 'STD1_32', 'PRI_32')}, flush=True)
        json.dump({'EbN0': db, 'frames_approx': frames, 'rows': out}, open(RES / f'ksweep_{code_name}.json', 'w'), indent=1)


# ------------------------------------------------------------------ noise + gate stats
def noise(code_name, K, db, nfail=1000, seed=99, e2s=(0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)):
    code = load_code(code_name); ang = load_angles(code_name, K)
    rng = np.random.default_rng(seed)
    store = []
    while len(store) < nfail:
        llr = channel(code, db, 20000, rng)
        h, _p, conv, _, p = bp_batch(code, llr, 50)
        store += [(llr[f], p[f]) for f in np.flatnonzero(~conv)]
    store = store[:nfail]
    gate = []
    cnt = {}
    qrng = np.random.default_rng(seed + 1)
    for l, p in store:
        I = Instance(code, l, p, K)
        const, terms = merged_terms(*I.pauli_terms())
        naive, walk, nmulti, n1 = cnot_counts(terms, K)
        locs = [len(s) for s in terms]
        gate.append((len(terms), nmulti, np.mean(locs), max(locs), naive, walk))
        o1 = osd_order_set(K, 1)
        cnt['OSD1'] = cnt.get('OSD1', 0) + int(I.codeword(int(o1[np.argmin(I.C[o1])])).any())
        cnt['EXH'] = cnt.get('EXH', 0) + int(I.codeword(int(np.argmin(I.C))).any())
        for m in ['PRI', 'WS1', 'WS2', 'STD1']:
            pr0 = method_probs(I, ang, m)
            pl = 1 if m in ('WS1', 'STD1') else 2
            # 1q gates per layer: K (cost single-Z) + RZ for multi-terms + mixer (3 for WS, 1 std) ; prep K
            n2 = pl * 2 * walk if False else pl * walk
            n1q = K + pl * (n1 + nmulti + (3 * K if m.startswith('WS') else K))
            for e2 in e2s:
                if m == 'PRI' and e2 > 0:
                    continue
                Fid = (1 - e2) ** n2 * (1 - e2 / 10) ** n1q
                pr = Fid * pr0 + (1 - Fid) / len(pr0)
                draws = qrng.choice(len(pr), size=32, p=pr)
                idx = np.r_[0, draws]
                k = f'{m}_{e2:g}'
                cnt[k] = cnt.get(k, 0) + int(I.codeword(int(idx[np.argmin(I.C[idx])])).any())
    G = np.array(gate)
    res = {'EbN0': db, 'K': K, 'n_fail': len(store), 'counts': cnt,
           'gate_mean': dict(zip(['terms', 'multi_terms', 'mean_locality', 'max_locality', 'cnot_naive', 'cnot_walk'], G.mean(0).tolist())),
           'gate_p90': dict(zip(['terms', 'multi_terms', 'mean_locality', 'max_locality', 'cnot_naive', 'cnot_walk'], np.percentile(G, 90, axis=0).tolist()))}
    json.dump(res, open(RES / f'noise_{code_name}_K{K}.json', 'w'), indent=1)
    print(res['gate_mean']); print({k: round(v / len(store), 3) for k, v in cnt.items()})


def ablation(code_name, K, db, nfail=2000, seed=31):
    code = load_code(code_name); rng = np.random.default_rng(seed)
    cnt = {'n': 0}
    while cnt['n'] < nfail:
        llr = channel(code, db, 20000, rng)
        h, pf, conv, _, pa = bp_batch(code, llr, 50)
        for f in np.flatnonzero(~conv):
            for tag, post in (('final', pf[f]), ('avg', pa[f]), ('chan', llr[f])):
                I = Instance(code, llr[f], post, K)
                o1 = osd_order_set(K, 1)
                cnt[tag + '_OSD0'] = cnt.get(tag + '_OSD0', 0) + int(I.codeword(0).any())
                cnt[tag + '_OSD1'] = cnt.get(tag + '_OSD1', 0) + int(I.codeword(int(o1[np.argmin(I.C[o1])])).any())
                cnt[tag + '_EXH'] = cnt.get(tag + '_EXH', 0) + int(I.codeword(int(np.argmin(I.C))).any())
                cnt[tag + '_SYN8'] = cnt.get(tag + '_SYN8', 0) + int(syndrome_local_exhaustive(code, post, 8).any())
            cnt['n'] += 1
            if cnt['n'] >= nfail:
                break
    json.dump({'EbN0': db, 'K': K, 'counts': cnt}, open(RES / f'ablation_{code_name}_K{K}.json', 'w'), indent=1)
    print({k: round(v / cnt['n'], 4) for k, v in cnt.items()})


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'train':
        train(sys.argv[2], int(sys.argv[3]))
    elif cmd == 'snr':
        snr_curve(sys.argv[2], int(sys.argv[3]), [2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
    elif cmd == 'snr_wimax':
        snr_curve('wimax576', int(sys.argv[2]), [1.75, 2.0, 2.25], min_err=60, max_frames=400_000, batch=20000)
    elif cmd == 'budget':
        budget(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    elif cmd == 'ksweep':
        ksweep(sys.argv[2], float(sys.argv[3]))
    elif cmd == 'ablation':
        ablation(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    elif cmd == 'noise':
        noise(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
