"""Two stronger adaptive classical baselines over the same OSD flip-pattern space
(added in revision 3). Same budget rule as classical.py: L cost queries
including OSD-0.

  BF_L : best-first search. Each tested pattern is a node. The next query is the
         untested one-flip neighbour (flip added or removed) with the lowest
         score  C(parent)/sigma_C + mu * d_q,  d_q = +/- log((1-pi_q)/pi_q)
         (+ for adding a flip, - for removing one). Uses both the observed
         cost and the BP prior; mu = 0 is pure cost-driven search.
  SA_L : simulated annealing with R restarts, geometric temperature schedule
         (T0 -> T0/50) and 1- or 2-bit moves (2-bit with probability p2),
         flip positions drawn in proportion to the clipped BP marginals.
         Restart 1 starts at OSD-0, the others at a draw from the BP marginals.
"""
import heapq
import numpy as np


def bf_search(I, L, mu=1.0, eps=1e-6):
    C = I.C; K = I.K
    sd = np.std(C) + 1e-12
    pi = np.clip(I.pflip, eps, 1 - eps)
    d_add = np.log((1 - pi) / pi)            # >0 when flipping is unlikely
    seen = {0}; used = 1; best = 0
    heap = []

    def push_children(e):
        ce = C[e] / sd
        for q in range(K):
            e2 = e ^ (1 << q)
            if e2 in seen:
                continue
            d = d_add[q] if not (e >> q) & 1 else -d_add[q]
            heapq.heappush(heap, (ce + mu * d, e2))

    push_children(0)
    while used < L and heap:
        _, e2 = heapq.heappop(heap)
        if e2 in seen:
            continue
        seen.add(e2); used += 1
        if C[e2] < C[best]:
            best = e2
        push_children(e2)
    return best


def sa_search(I, L, rng, R=2, t0=0.3, p2=0.3, eps=0.15):
    C = I.C; K = I.K
    sd = np.std(C) + 1e-12
    pi = np.clip(I.pflip, eps, 1 - eps); w = pi / pi.sum()
    best = 0; used = 1
    per = [(L - 1) // R + (1 if i < (L - 1) % R else 0) for i in range(R)]
    bits = 1 << np.arange(K)
    for r, m in enumerate(per):
        if m <= 0:
            continue
        if r == 0:
            e = 0
        else:
            e = int(((rng.random(K) < pi).astype(np.int64)) @ bits); used += 1; m -= 1
            if C[e] < C[best]:
                best = e
        ce = C[e]
        for s in range(m):
            T = t0 * sd * (1 / 50) ** (s / max(1, m - 1))
            if rng.random() < p2:
                q = rng.choice(K, size=2, replace=False, p=w); e2 = e ^ int(bits[q[0]]) ^ int(bits[q[1]])
            else:
                e2 = e ^ int(bits[rng.choice(K, p=w)])
            c2 = C[e2]; used += 1
            if c2 <= ce or rng.random() < np.exp(-(c2 - ce) / T):
                e, ce = e2, c2
            if c2 < C[best]:
                best = e2
    return best
