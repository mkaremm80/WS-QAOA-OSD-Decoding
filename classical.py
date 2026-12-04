"""Adaptive classical search baselines over the same OSD flip-pattern space.
Every method gets the same budget L of cost queries (re-encoded candidates),
counting OSD-0 as the first query. Repeated candidates count again, as for the
quantum samplers (a repeated shot also uses a query).

  MH_L   : Metropolis search, BP-informed single-flip proposals, best visited kept
  BEAM_L : beam (best-first) search outward from OSD-0, candidates ranked by BP prior
  CE_L   : cross-entropy method, product distribution started from BP marginals
"""
import numpy as np
from core2 import log_prior


def mh_search(I, L, rng, tau=0.2, eps=0.15):
    C = I.C; K = I.K
    pi = np.clip(I.pflip, eps, 1 - eps); w = pi / pi.sum()
    T = tau * (np.std(C) + 1e-12)
    e = 0; ce = C[0]; best = 0
    for _ in range(L - 1):
        q = rng.choice(K, p=w)
        e2 = e ^ (1 << int(q)); c2 = C[e2]
        if c2 <= ce or rng.random() < np.exp(-(c2 - ce) / T):
            e, ce = e2, c2
            if ce < C[best]:
                best = e
    return best


def beam_search(I, L, B=2):
    C = I.C; K = I.K
    lp1 = np.log(np.clip(I.pflip, 1e-12, 1)) - np.log(np.clip(1 - I.pflip, 1e-12, 1))   # gain in log-prior per added flip
    seen = {0}; used = 1; best = 0
    beam = [0]
    while used < L:
        cands = {}
        for b in beam:
            for q in range(K):
                if not (b >> q) & 1:
                    e2 = b | (1 << q)
                    if e2 not in seen:
                        # priority: prior log-probability of the new pattern
                        pr = sum(lp1[t] for t in range(K) if (e2 >> t) & 1)
                        cands[e2] = max(cands.get(e2, -np.inf), pr)
        if not cands:
            break
        order = sorted(cands, key=lambda x: -cands[x])
        level = []
        for e2 in order:
            if used >= L:
                break
            seen.add(e2); used += 1; level.append(e2)
            if C[e2] < C[best]:
                best = e2
        beam = sorted(level, key=lambda x: C[x])[:B]
    return best


def ce_search(I, L, rng, iters=3, rho=0.25, alpha=0.7, eps=0.15):
    C = I.C; K = I.K
    p = np.clip(I.pflip, eps, 1 - eps).copy()
    best = 0; pool_e = [0]; pool_c = [C[0]]
    budget = L - 1
    per = [budget // iters + (1 if i < budget % iters else 0) for i in range(iters)]
    bits = 1 << np.arange(K)
    for m in per:
        if m <= 0:
            continue
        x = (rng.random((m, K)) < p).astype(np.int64)
        idx = x @ bits
        cs = C[idx]
        pool_e.extend(idx.tolist()); pool_c.extend(cs.tolist())
        j = int(np.argmin(pool_c)); best = pool_e[j]
        ne = max(1, int(np.ceil(rho * len(pool_e))))
        el = np.array(pool_e)[np.argsort(pool_c)[:ne]]
        freq = ((el[:, None] >> np.arange(K)) & 1).mean(0)
        p = np.clip(alpha * freq + (1 - alpha) * p, eps / 3, 1 - eps / 3)
    return best
