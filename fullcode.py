"""Comparison with a full-code QAOA decoder (one qubit per code bit, parity
checks as penalty terms) on a short (16,8) LDPC code where both can be simulated.
python fullcode.py  -> results/fullcode.json
"""
import json, time
import numpy as np
from scipy.optimize import minimize
from core2 import *

RES = HERE / 'results'
EPS = 0.15
S = 32


def make_code(seed=7):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(4000):
        H = np.zeros((8, 16), np.uint8)
        cols = rng.permutation(np.repeat(np.arange(8), 6))   # check sockets
        ok = True
        for v in range(16):
            s = cols[3 * v:3 * v + 3]
            if len(set(s)) < 3:
                ok = False; break
            H[s, v] = 1
        if not ok or gf2_rank(H) < 8:
            continue
        c4 = girth4_count(H)
        if best is None or c4 < best[0]:
            best = (c4, H.copy())
    H = best[1]
    c = Code(H, '(16,8) regular'); c.punct = np.array([], int); c.Rtx = c.R
    return c


def full_cost(code, llr, A):
    """C(x) = sum_i |l_i| 1[x_i != h_i] + A * (#unsatisfied checks), x in {0,1}^N."""
    N = code.N
    h = (llr < 0).astype(np.uint8)
    w = np.abs(llr)
    a = np.zeros(1 << N)
    bits = (1 << np.arange(N)).astype(np.int64)
    s = 1.0 - 2.0 * h
    a[0] = w.sum() / 2 + A * code.M / 2
    np.add.at(a, bits, -w / 2 * s)
    masks = code.H.astype(np.int64) @ bits
    np.add.at(a, masks, -A / 2)
    return fwht(a), masks


def valid_mask(code, N):
    # syndrome of every x in {0,1}^N
    x = np.arange(1 << N, dtype=np.int64)
    ok = np.ones(1 << N, bool)
    for row in code.H:
        m = int(sum(1 << i for i in np.flatnonzero(row)))
        par = np.zeros(1 << N, np.int64)
        y = x & m
        while True:
            par ^= y & 1
            y >>= 1
            if not y.any():
                break
        ok &= par == 0
    return ok


def main():
    code = make_code()
    N, k = code.N, code.k
    print('code', code.H.shape, 'rank', code.rank, '4-cycles', girth4_count(code.H), flush=True)
    VALID = valid_mask(code, N)
    db = 3.0
    rng = np.random.default_rng(5)
    store = []
    while len(store) < 1100:
        llr = channel(code, db, 20000, rng)
        h, pf, conv, _, pa = bp_batch(code, llr, 50)
        store += [(llr[f], pa[f]) for f in np.flatnonzero(~conv)]
    train, test = store[:100], store[100:1100]
    res = {'code_H': code.H.tolist(), 'EbN0': db, 'n_test': len(test), 'S': S}

    # ---- full-code QAOA: choose penalty A and train angles (std and channel warm start)
    def fc_probs(l, A, x, ws):
        C, _ = full_cost(code, l, A)
        p = len(x) // 2
        # warm start: probability that code bit i equals 1, from the channel LLR
        prior = 1 / (1 + np.exp(np.clip(l, -50, 50))) if ws else None
        return C, qaoa_probs2(C, x[:p], x[p:], prior=prior, eps=EPS)

    def truth_prob(l, A, x, ws):
        C, pr = fc_probs(l, A, x, ws)
        return pr[0]                       # all-zero codeword index 0

    # standard (uniform-start) full-code QAOA: trained in a previous run (log in fullcode_std.log)
    best_cfg = {(False, 1): (7.704409962151995, 1.0, np.array([2.044, -0.301])),
                (False, 2): (4.886908216858942, 1.0, np.array([1.482, 1.9, -0.794, -0.255]))}
    for ws in (True,):
        best = None
        for Af in (1.0, 3.0):
            for p in (1, 2):
                obj = lambda x: -np.mean([np.log(truth_prob(l, Af * np.median(np.abs(l)), x, ws) + 1e-9) for l, _ in train[:25]])
                x0 = np.r_[[0.6] * p, [0.3] * p] if ws else np.r_[[0.8] * p, [-0.3] * p]
                r = minimize(obj, x0, method='Nelder-Mead', options={"maxiter": 150 * p, "xatol": 1e-3, "fatol": 1e-4})
                print('fullcode ws' if ws else 'fullcode std', 'A', Af, 'p', p, np.round(r.x, 3), -r.fun, flush=True)
                if best is None or r.fun < best[0]:
                    best = (r.fun, Af, p, r.x)
                best_cfg[(ws, p)] = best_cfg.get((ws, p), (np.inf,))
                if r.fun < best_cfg[(ws, p)][0]:
                    best_cfg[(ws, p)] = (r.fun, Af, r.x)
    # ---- proposed (K-qubit, codeword space): reuse CCSDS-trained WS angles (transfer)
    ang = json.load(open(RES / 'angles_ccsds128_K12.json'))['angles']
    qrng = np.random.default_rng(9)
    cnt = {}
    vfrac = {}
    for l, pa in test:
        # full-code variants
        for (ws, p), (_, Af, x) in best_cfg.items():
            key = f'FC_{"WS" if ws else "STD"}{p}'
            C, pr = fc_probs(l, Af * np.median(np.abs(l)), x, ws)
            draws = qrng.choice(len(C), size=S, p=pr)
            v = VALID[draws]
            vfrac[key] = vfrac.get(key, 0) + v.mean()
            D = np.abs(l) @ (((draws[:, None] >> np.arange(N)) & 1) != (l < 0)).T
            if v.any():
                j = draws[v][np.argmin(D[v])]
                err = j != 0
            else:
                err = True
            cnt[key] = cnt.get(key, 0) + int(err)
        # ML (exhaustive over the 2^k codewords)
        cw = np.flatnonzero(VALID)
        Dc = np.abs(l) @ (((cw[:, None] >> np.arange(N)) & 1) != (l < 0)).T
        cnt['ML'] = cnt.get('ML', 0) + int(cw[np.argmin(Dc)] != 0)
        # proposed
        for K in (4, 6, 8):
            I = FastInstance(code, l, pa, K)
            cnt[f'EXH_K{K}'] = cnt.get(f'EXH_K{K}', 0) + int(I.is_error(int(np.argmin(I.C))))
            for p in (1, 2):
                g, b = ang[f'WS{p}']
                pr = ws_probs(I, g, b)
                draws = np.r_[0, qrng.choice(len(pr), size=S, p=pr)]
                key = f'PROP_WS{p}_K{K}'
                cnt[key] = cnt.get(key, 0) + int(I.is_error(int(draws[np.argmin(I.C[draws])])))
    res['counts'] = cnt
    res['valid_fraction'] = {k: v / len(test) for k, v in vfrac.items()}
    res['valid_fraction_uniform'] = float(VALID.mean())
    res['fullcode_cfg'] = {f'{"WS" if ws else "STD"}{p}': {'A_factor': Af, 'angles': list(map(float, x))} for (ws, p), (_, Af, x) in best_cfg.items()}
    json.dump(res, open(RES / 'fullcode.json', 'w'), indent=1)
    print({k: round(v / len(test), 3) for k, v in cnt.items()}); print(res['valid_fraction'])


if __name__ == '__main__':
    main()
