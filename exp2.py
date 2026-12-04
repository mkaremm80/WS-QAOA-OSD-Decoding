"""Journal-version Monte Carlo campaigns.
python exp2.py budget  K n            -> results/budget2_K{K}.json   (CCSDS, 3 dB)
python exp2.py snr     code K [chan]  -> results/snr2_{code}_K{K}[_ray].json
python exp2.py robust                 -> results/robust.json
"""
import sys, json, time
import numpy as np
from scipy.optimize import minimize
from core2 import *

RES = HERE / 'results'
EPS = 0.15


def load_ang():
    a2 = json.load(open(RES / 'angles2_ccsds128.json'))
    a1 = json.load(open(RES / 'angles_ccsds128_K12.json'))['angles']
    ang = {}
    for p in (1, 2, 3, 4):
        g, b = a2[f'K12_WS{p}'][:2]
        ang[f'WS{p}'] = (np.array(g), np.array(b))
    for p in (4, 6, 8):
        if f'K12_LR{p}' in a2:
            g, b = a2[f'K12_LR{p}'][:2]
            ang[f'LR{p}'] = (np.array(g), np.array(b))
    for p in (1, 2):
        ang[f'STD{p}'] = (np.array(a1[f'STD{p}'][0]), np.array(a1[f'STD{p}'][1]))
    return ang


def probs_for(I, m, ang):
    if m == 'PRI':
        lp = log_prior(I.pflip, EPS); pr = np.exp(lp - lp.max()); return pr / pr.sum()
    if m == 'UNI':
        return np.full(len(I.C), 1 / len(I.C))
    g, b = ang[m]
    if m.startswith('STD'):
        return std_probs(I, g, b)
    return ws_probs(I, g, b, EPS)


def decode(I, methods, ang, qrng, record_pg=()):
    """methods: list of strings. Returns dict of error flags (+ p_ground values)."""
    C = I.C; out = {}
    jstar = int(np.argmin(C))
    cache = {}
    for m in methods:
        if m.startswith('OSD'):
            s = osd_set(I.K, int(m[3:]))
            out[m] = I.is_error(s[np.argmin(C[s])])
        elif m == 'EXH':
            out[m] = I.is_error(jstar)
        elif m.startswith('PRIL_'):
            L = int(m.split('_')[1])
            s = prior_list(I.pflip, L)
            out[m] = I.is_error(s[np.argmin(C[s])])
        else:
            base, S = m.split('_'); S = int(S)
            if base not in cache:
                pr = probs_for(I, base, ang)
                cache[base] = (pr, qrng.choice(len(pr), size=512, p=pr))
            d = np.r_[0, cache[base][1][:S]]
            out[m] = I.is_error(d[np.argmin(C[d])])
    for m in record_pg:
        if m not in cache:
            cache[m] = (probs_for(I, m, ang), None)
        out['pg_' + m] = float(cache[m][0][jstar])
    out['jstar_zero'] = jstar == 0
    out['jstar_weight'] = int(bin(jstar).count('1'))
    return out


def failures(code, db, n, seed, chan=channel, batch=20000):
    rng = np.random.default_rng(seed); out = []; frames = 0
    while len(out) < n:
        llr = chan(code, db, batch, rng)
        h, _, conv, _, pa = bp_batch(code, llr, 50); frames += batch
        out += [(llr[f], pa[f]) for f in np.flatnonzero(~conv)]
    return out[:n], frames


SHOTS = (8, 16, 32, 64, 128, 256)


def budget(K, n):
    code = load_code2('ccsds128'); ang = load_ang()
    fails, frames = failures(code, 3.0, n, 77)
    samplers = ['PRI', 'WS1', 'WS2', 'WS3', 'WS4'] + [k for k in ang if k.startswith('LR')]
    if K <= 12:
        samplers += ['STD1', 'STD2', 'UNI']
    if K >= 20:
        samplers = ['PRI', 'WS2', 'WS4', 'LR6', 'LR8']
    methods = ['OSD0', 'OSD1', 'OSD2', 'OSD3', 'EXH'] + [f'PRIL_{L}' for L in (9, 17, 33, 65, 129, 257)]
    methods += [f'{m}_{S}' for m in samplers for S in SHOTS]
    qrng = np.random.default_rng(78 + K)
    cnt = {}; pgs = {}; t0 = time.time()
    for i, (l, pa) in enumerate(fails):
        I = FastInstance(code, l, pa, K)
        o = decode(I, methods, ang, qrng, record_pg=samplers)
        for k, v in o.items():
            if k.startswith('pg_'):
                pgs.setdefault(k[3:], []).append(v)
            elif k == 'jstar_weight':
                pgs.setdefault('jstar_weight', []).append(v)
            else:
                cnt[k] = cnt.get(k, 0) + int(v)
        if (i + 1) % 100 == 0:
            print(K, i + 1, f'{time.time()-t0:.0f}s', {k: round(cnt[k] / (i + 1), 3) for k in ('OSD1', 'OSD2', 'OSD3', 'EXH', 'PRIL_33', 'WS2_32', 'WS4_32')}, flush=True)
            json.dump({'K': K, 'EbN0': 3.0, 'n_fail': i + 1, 'frames_approx': frames, 'counts': cnt, 'pg': pgs},
                      open(RES / f'budget2_K{K}.json', 'w'))
    json.dump({'K': K, 'EbN0': 3.0, 'n_fail': len(fails), 'frames_approx': frames, 'counts': cnt, 'pg': pgs},
              open(RES / f'budget2_K{K}.json', 'w'))


SNR_METHODS = ['OSD1', 'OSD2', 'EXH', 'PRIL_33', 'PRI_32', 'STD2_32', 'WS2_32', 'LR6_32']
GRID = {'ccsds128': [2.0, 2.5, 3.0, 3.5, 4.0, 4.5], 'nr160': [1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        'wimax576': [1.5, 1.75, 2.0, 2.25, 2.5]}
GRID_RAY = {'ccsds128': [4.0, 5.0, 6.0, 7.0, 8.0]}


def snr(code_name, K, chan_name='awgn', min_err=100, max_frames=3_000_000):
    code = load_code2(code_name); ang = load_ang()
    chan = channel if chan_name == 'awgn' else channel_rayleigh
    dbs = GRID[code_name] if chan_name == 'awgn' else GRID_RAY[code_name]
    methods = list(SNR_METHODS)
    if code_name == 'ccsds128' and chan_name == 'awgn':
        methods += ['SYN8']
    rng = np.random.default_rng(2024); qrng = np.random.default_rng(2025)
    tag = f'snr2_{code_name}_K{K}' + ('' if chan_name == 'awgn' else '_ray')
    rows = []
    for db in dbs:
        t0 = time.time(); cnt = {}; frames = 0; bp = 0; undet = 0; calls = 0
        while True:
            bs = 10000 if (code.N > 300 or db < 2.5) else 50000
            llr = chan(code, db, bs, rng)
            h, _, conv, _, pa = bp_batch(code, llr, 50); frames += bs
            wc = conv & h.any(1); undet += int(wc.sum())
            fl = np.flatnonzero(~conv); calls += len(fl); bp += len(fl) + int(wc.sum())
            for f in fl:
                I = FastInstance(code, llr[f], pa[f], K)
                o = decode(I, [m for m in methods if m != 'SYN8'], ang, qrng)
                if 'SYN8' in methods:
                    o['SYN8'] = bool(syndrome_local_exhaustive(code, pa[f], 8).any())
                for k, v in o.items():
                    if k in methods:
                        cnt[k] = cnt.get(k, 0) + int(v)
            best = min(cnt.get('EXH', 0), cnt.get('LR6_32', 0)) + undet
            cap = max_frames if code.N < 300 else 400_000
            if (best >= min_err and frames >= 20000) or frames >= cap:
                break
        row = {'EbN0': db, 'frames': frames, 'BP': bp, 'undetected_BP': undet, 'calls': calls}
        row.update({k: v + undet for k, v in cnt.items()})
        rows.append(row)
        print(tag, db, frames, f"BP={bp/frames:.2e} EXH={row['EXH']/frames:.2e} LR6={row['LR6_32']/frames:.2e} OSD1={row['OSD1']/frames:.2e} t={time.time()-t0:.0f}s", flush=True)
        json.dump(rows, open(RES / f'{tag}.json', 'w'), indent=1)


def robust():
    """WS-QAOA p=2 angles trained at different SNRs and set sizes; evaluated
    (S=32, K=12) on BP failures at 2.5, 3.0, 3.5 dB."""
    code = load_code2('ccsds128')
    from train2 import collect, obj_factory
    a2 = json.load(open(RES / 'angles2_ccsds128.json'))
    x0 = np.r_[a2['K12_WS2'][0], a2['K12_WS2'][1]]
    configs = {}
    for db in (2.5, 3.5):
        ins = collect(code, 12, 150, db=db, seed=303)
        r = minimize(obj_factory(ins), x0, method='Nelder-Mead', options={'maxiter': 1200, 'xatol': 1e-4, 'fatol': 1e-5})
        configs[f'train_{db}dB_n150'] = r.x
        print('trained', db, r.x, flush=True)
    configs['train_3.0dB_n150'] = x0
    ins = collect(code, 12, 150, db=3.0, seed=404)
    for nn in (10, 25, 50):
        r = minimize(obj_factory(ins[:nn]), np.array([0.6, 0.6, 0.3, 0.3]), method='Nelder-Mead', options={'maxiter': 1200, 'xatol': 1e-4, 'fatol': 1e-5})
        configs[f'train_3.0dB_n{nn}'] = r.x
        print('trained n', nn, r.x, flush=True)
    out = {'angles': {k: list(map(float, v)) for k, v in configs.items()}, 'eval': {}}
    for db in (2.5, 3.0, 3.5):
        fails, _ = failures(code, db, 1000, 909 + int(10 * db))
        insts = [FastInstance(code, l, pa, 12) for l, pa in fails]
        qrng = np.random.default_rng(1)
        o1 = osd_set(12, 1); o2 = osd_set(12, 2)
        ev = {'OSD1': np.mean([I.is_error(o1[np.argmin(I.C[o1])]) for I in insts]),
              'OSD2': np.mean([I.is_error(o2[np.argmin(I.C[o2])]) for I in insts]),
              'EXH': np.mean([I.is_error(int(np.argmin(I.C))) for I in insts])}
        for k, x in configs.items():
            errs = []
            for I in insts:
                pr = ws_probs(I, x[:2], x[2:], EPS)
                d = np.r_[0, qrng.choice(len(pr), 32, p=pr)]
                errs.append(I.is_error(d[np.argmin(I.C[d])]))
            ev[k] = float(np.mean(errs))
        out['eval'][str(db)] = {k: float(v) for k, v in ev.items()}
        print(db, out['eval'][str(db)], flush=True)
    json.dump(out, open(RES / 'robust.json', 'w'), indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'budget':
        budget(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == 'snr':
        snr(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else 'awgn')
    elif cmd == 'robust':
        robust()


# ------------------------------------------------------------------ revision: paired data + adaptive classical baselines
from classical import mh_search, beam_search, ce_search
LS = (9, 17, 33, 65, 129, 257)


def budget3(K, n, start=0, stop=None, tag=''):
    """Same as budget(), plus per-frame error flags (for paired tests) and the
    adaptive classical baselines MH / BEAM / CE (separate RNG, so the quantum
    draws are identical to budget())."""
    code = load_code2('ccsds128'); ang = load_ang()
    fails, frames = failures(code, 3.0, n, 77)
    stop = len(fails) if stop is None else stop
    samplers = ['PRI', 'WS1', 'WS2', 'WS3', 'WS4'] + [k for k in ang if k.startswith('LR')]
    if K <= 12:
        samplers += ['STD1', 'STD2', 'UNI']
    if K >= 20:
        samplers = ['PRI', 'WS2', 'WS4', 'LR6', 'LR8']
    methods = ['OSD0', 'OSD1', 'OSD2', 'OSD3', 'EXH'] + [f'PRIL_{L}' for L in LS]
    methods += [f'{m}_{S}' for m in samplers for S in SHOTS]
    qrng = np.random.default_rng(78 + K + 1000 * start)
    crng = np.random.default_rng(5000 + K + 1000 * start)
    flags = {}; pgs = {}; t0 = time.time()
    fn = RES / f'budget3_K{K}{tag}.json'
    for i, (l, pa) in enumerate(fails[start:stop]):
        I = FastInstance(code, l, pa, K)
        o = decode(I, methods, ang, qrng, record_pg=samplers)
        for L in LS:
            o[f'MH_{L}'] = I.is_error(mh_search(I, L, crng, tau=0.1))
            o[f'BEAM_{L}'] = I.is_error(beam_search(I, L, B=2))
            o[f'CE_{L}'] = I.is_error(ce_search(I, L, crng, iters=4, rho=0.3))
        for k, v in o.items():
            if k.startswith('pg_'):
                pgs.setdefault(k[3:], []).append(v)
            elif k == 'jstar_weight':
                pgs.setdefault('jstar_weight', []).append(v)
            else:
                flags[k] = flags.get(k, '') + ('1' if v else '0')
        if (i + 1) % 50 == 0 or i + 1 == stop - start:
            m = i + 1
            print(K, tag, m, f'{time.time()-t0:.0f}s', {k: round(flags[k].count('1') / m, 3) for k in ('OSD1', 'OSD2', 'EXH', 'PRIL_33', 'BEAM_33', 'MH_33', 'CE_33', 'WS4_32', 'LR6_32')}, flush=True)
            json.dump({'K': K, 'EbN0': 3.0, 'start': start, 'n_fail': m, 'frames_approx': frames,
                       'counts': {k: v.count('1') for k, v in flags.items()}, 'flags': flags, 'pg': pgs}, open(fn, 'w'))


if __name__ == '__main__' and sys.argv[1] == 'budget3':
    K = int(sys.argv[2]); n = int(sys.argv[3])
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    stop = int(sys.argv[5]) if len(sys.argv) > 5 else None
    tag = sys.argv[6] if len(sys.argv) > 6 else ''
    budget3(K, n, start, stop, tag)
