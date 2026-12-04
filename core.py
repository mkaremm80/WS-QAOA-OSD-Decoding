"""Core library: LDPC codes, batched BP, BP-OSD reprocessing space, QAOA samplers.

Proposed idea: after a BP failure, build the OSD candidate space on the K least
reliable most-reliable-basis (MRB) positions.  Every K-bit pattern maps to a
valid codeword, and its soft (correlation-discrepancy) metric is a weighted sum
of Pauli-Z strings.  A reliability warm-started QAOA samples this space.
"""
import numpy as np
import scipy.sparse as sp
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- codes
def read_alist(path):
    tok = open(path).read().split()
    it = iter(tok)
    N, M = int(next(it)), int(next(it))
    dvmax, dcmax = int(next(it)), int(next(it))
    vdeg = [int(next(it)) for _ in range(N)]
    cdeg = [int(next(it)) for _ in range(M)]
    rest = [int(x) for x in it]
    H = np.zeros((M, N), np.uint8)
    # variable lists: either padded to dvmax or exact degrees
    if len(rest) >= N * dvmax + M * dcmax:
        vl = rest[:N * dvmax]
        for v in range(N):
            for c in vl[v * dvmax:(v + 1) * dvmax]:
                if c > 0:
                    H[c - 1, v] = 1
    else:
        pos = 0
        for v in range(N):
            for c in rest[pos:pos + vdeg[v]]:
                H[c - 1, v] = 1
            pos += vdeg[v]
    return H


def gf2_rank(A):
    A = A.copy() % 2
    m, n = A.shape
    r = 0
    for c in range(n):
        piv = np.flatnonzero(A[r:, c])
        if piv.size == 0:
            continue
        p = r + piv[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        rows = np.flatnonzero(A[:, c])
        rows = rows[rows != r]
        A[rows] ^= A[r]
        r += 1
        if r == m:
            break
    return r


def girth4_count(H):
    G = H.astype(int) @ H.T.astype(int)
    np.fill_diagonal(G, 0)
    return int((G * (G - 1) // 2).sum() // 2)


class Code:
    def __init__(self, H, name):
        self.H = H.astype(np.uint8)
        self.name = name
        self.M, self.N = H.shape
        self.rank = gf2_rank(self.H)
        self.k = self.N - self.rank
        self.R = self.k / self.N
        e = np.argwhere(self.H == 1)          # sorted by check
        self.ec, self.ev = e[:, 0], e[:, 1]
        E = len(self.ec)
        self.E = E
        self.Bv = sp.csr_matrix((np.ones(E), (np.arange(E), self.ev)), shape=(E, self.N))
        self.Bc = sp.csr_matrix((np.ones(E), (np.arange(E), self.ec)), shape=(E, self.M))
        self.Hs = sp.csr_matrix(self.H.astype(np.int32))


def load_code(name):
    if name == 'ccsds128':
        return Code(read_alist(HERE / 'CCSDS_64_128.alist'), 'CCSDS (128,64)')
    if name == 'wimax576':
        return Code(read_alist(HERE / 'WIMAX_288_576.alist'), 'WiMAX (576,288)')
    if name == 'reg96':
        return Code(np.loadtxt(HERE / 'H_96_48.txt', dtype=np.uint8), '(96,48) regular')
    if name == 'reg48':
        return Code(np.loadtxt(HERE / 'H_48_24.txt', dtype=np.uint8), '(48,24) regular')
    raise ValueError(name)


# ---------------------------------------------------------------- BP
def _phi(x):
    x = np.clip(x, 1e-9, 35.0)
    return -np.log(np.tanh(x / 2.0))


def bp_batch(code, llr, max_iter=50):
    """Flooding sum-product BP (log-domain) on a batch of frames.
    Returns hard decisions, posterior LLRs, converged flag, iterations used."""
    F = llr.shape[0]
    ev, ec = code.ev, code.ec
    q = llr[:, ev].copy()
    post = llr.copy()
    hard = (post < 0).astype(np.uint8)
    conv = np.zeros(F, bool)
    iters = np.full(F, max_iter)
    active = np.arange(F)
    acc = np.zeros_like(llr)
    for it in range(max_iter):
        qa = q[active]
        mag = _phi(np.abs(qa))
        neg = (qa < 0).astype(np.int32)
        Sc = mag @ code.Bc            # (A, M)
        Pc = neg @ code.Bc
        ext = _phi(Sc[:, ec] - mag)
        par = (Pc[:, ec].astype(np.int64) - neg) & 1
        r = np.where(par == 1, -ext, ext)
        sv = r @ code.Bv              # (A, N)
        pa = llr[active] + sv
        post[active] = pa
        acc[active] += pa
        q[active] = np.clip(pa[:, ev] - r, -60, 60)
        h = (pa < 0).astype(np.uint8)
        hard[active] = h
        syn = (code.Hs @ h.T.astype(np.int32)) & 1
        ok = ~syn.any(axis=0)
        done = active[ok]
        conv[done] = True
        iters[done] = it + 1
        active = active[~ok]
        if active.size == 0:
            break
    # average posterior over the iterations (used only for failed frames,
    # which always run max_iter iterations)
    return hard, post, conv, iters, acc / max_iter


# ---------------------------------------------------------------- OSD space
def osd_space(code, rel, hard_basis):
    """Gaussian elimination with columns ordered from least to most reliable.
    Pivot columns (least reliable independent set) are parity positions; the
    non-pivot columns form the MRB.  Returns MRB indices (ascending reliability),
    pivot columns, matrix A with c[piv] = A @ c[mrb] (mod 2), and c0."""
    order = np.argsort(rel)                # least reliable first
    Hp = code.H[:, order].copy()
    m, n = Hp.shape
    r = 0
    pivcols = []
    for c in range(n):
        if r == m:
            break
        rows = np.flatnonzero(Hp[r:, c])
        if rows.size == 0:
            continue
        p = r + rows[0]
        if p != r:
            Hp[[r, p]] = Hp[[p, r]]
        rr = np.flatnonzero(Hp[:, c]); rr = rr[rr != r]
        Hp[rr] ^= Hp[r]
        pivcols.append(c)
        r += 1
    pivcols = np.array(pivcols)
    mask = np.ones(n, bool); mask[pivcols] = False
    nonpiv = np.flatnonzero(mask)
    # reduced rows: x_piv[i] + sum_j Hp[i, nonpiv_j] x_nonpiv_j = 0
    A = Hp[:r][:, nonpiv]                  # r x k
    piv = order[pivcols]
    mrb = order[nonpiv]                    # ascending reliability within MRB
    cm = hard_basis[mrb].astype(np.uint8)
    c0 = np.zeros(n, np.uint8)
    c0[mrb] = cm
    c0[piv] = (A.astype(np.int32) @ cm) & 1
    return mrb, piv, A, c0


def patterns(K):
    x = np.arange(1 << K, dtype=np.int64)[:, None]
    return ((x >> np.arange(K)) & 1).astype(np.uint8)


_PAT = {}


def get_pat(K):
    if K not in _PAT:
        _PAT[K] = patterns(K)
    return _PAT[K]


class Instance:
    """Reprocessing instance for one BP-failed frame."""

    def __init__(self, code, llr_ch, post, K, order_by='post'):
        rel = np.abs(post) if order_by == 'post' else np.abs(llr_ch)
        hb = (post < 0).astype(np.uint8)
        mrb, piv, A, c0 = osd_space(code, rel, hb)
        self.K = K
        self.T = mrb[:K]                   # K least reliable MRB bits
        self.piv = piv
        self.c0 = c0
        self.AT = A[:, :K]                 # parity dependence on test bits
        self.w = np.abs(llr_ch)
        self.hch = (llr_ch < 0).astype(np.uint8)
        # flip prior for warm start (BP posterior of test bits)
        self.pflip = 1.0 / (1.0 + np.exp(np.minimum(np.abs(post[self.T]), 50)))
        P = get_pat(K)
        cpar = (P.astype(np.int32) @ self.AT.T.astype(np.int32) & 1) ^ c0[piv][None, :]
        ctest = P ^ c0[self.T][None, :]
        rest = np.setdiff1d(np.arange(code.N), np.r_[self.T, piv])
        D0 = float(self.w[rest] @ (c0[rest] != self.hch[rest]))
        self.D0 = D0
        self.C = D0 + (cpar != self.hch[piv][None, :]) @ self.w[piv] + (ctest != self.hch[self.T][None, :]) @ self.w[self.T]
        self.P = P
        self.code = code

    def codeword(self, idx):
        e = self.P[idx]
        c = self.c0.copy()
        c[self.T] ^= e
        c[self.piv] ^= ((self.AT.astype(np.int32) @ e) & 1).astype(np.uint8)
        return c

    # Pauli-Z expansion of the cost: list of (weight, support) — used for
    # locality / gate statistics and the exact identity check.
    def pauli_terms(self):
        terms = []
        const = self.D0
        sig_par = (-1.0) ** (self.c0[self.piv] ^ self.hch[self.piv])
        for i in range(len(self.piv)):
            supp = tuple(np.flatnonzero(self.AT[i]))
            wi = self.w[self.piv[i]]
            const += wi / 2
            if len(supp) == 0:
                const -= wi / 2 * sig_par[i]
            else:
                terms.append((-wi / 2 * sig_par[i], supp))
        sig_t = (-1.0) ** (self.c0[self.T] ^ self.hch[self.T])
        for q in range(self.K):
            wq = self.w[self.T[q]]
            const += wq / 2
            terms.append((-wq / 2 * sig_t[q], (q,)))
        return const, terms


def merged_terms(const, terms):
    d = {}
    for w, s in terms:
        d[s] = d.get(s, 0.0) + w
    return const, {s: w for s, w in d.items() if abs(w) > 1e-12}


def eval_pauli(const, terms, K):
    P = get_pat(K)
    Z = 1 - 2 * P.astype(float)
    v = np.full(P.shape[0], const)
    for s, w in terms.items():
        v += w * np.prod(Z[:, list(s)], axis=1)
    return v


# ---------------------------------------------------------------- QAOA
def _apply_1q(psi, U, q, K):
    # psi index bit q  <-> pattern bit q (little endian)
    step = 1 << q
    a = psi.reshape(-1, 2, step)
    a0 = a[:, 0, :].copy(); a1 = a[:, 1, :].copy()
    a[:, 0, :] = U[0, 0] * a0 + U[0, 1] * a1
    a[:, 1, :] = U[1, 0] * a0 + U[1, 1] * a1
    return a.reshape(-1)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], complex)


def rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], complex)


def rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], complex)


def norm_cost(C):
    # Shift is a global phase; scale = std of the diagonal = sqrt(sum of squared
    # non-identity Pauli weights) -> computable from Hamiltonian coefficients.
    sd = np.std(C)
    return (C - C.mean()) / (sd if sd > 1e-12 else 1.0)


def qaoa_probs(C, gammas, betas, prior=None, eps=0.0):
    """p-layer QAOA.  prior=None -> standard (|+>, X mixer).
    prior=flip probabilities -> warm start: R_Y(theta_q)|0>, mixer
    R_Y(theta) R_Z(-2 beta) R_Y(-theta) (Egger et al.)."""
    K = int(round(np.log2(len(C))))
    Cn = norm_cost(C)
    if prior is None:
        psi = np.ones(1 << K, complex) / np.sqrt(1 << K)
        mix = [rx(2 * b) for b in betas]
        Us = [[m] * K for m in mix]
    else:
        c = np.clip(prior, eps, 1 - eps)
        th = 2 * np.arcsin(np.sqrt(c))
        psi = np.zeros(1 << K, complex); psi[0] = 1.0
        for q in range(K):
            psi = _apply_1q(psi, ry(th[q]), q, K)
        Us = [[ry(th[q]) @ rz(-2 * b) @ ry(-th[q]) for q in range(K)] for b in betas]
    for g, U in zip(gammas, Us):
        psi = psi * np.exp(-1j * g * Cn)
        for q in range(K):
            psi = _apply_1q(psi, U[q], q, K)
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


def prior_probs(prior, K, eps=0.0):
    c = np.clip(prior, eps, 1 - eps)
    P = get_pat(K)
    return np.prod(np.where(P == 1, c[None, :], 1 - c[None, :]), axis=1)


def best_of_samples(C, probs, S, rng):
    idx = rng.choice(len(C), size=S, p=probs)
    idx = np.r_[0, idx]                     # OSD-0 candidate always included
    j = idx[np.argmin(C[idx])]
    return int(j), len(np.unique(idx))


def osd_order_set(K, order):
    P = get_pat(K)
    return np.flatnonzero(P.sum(axis=1) <= order)


# ---------------------------------------------------------------- gates
def cnot_counts(terms, K):
    """CNOT count of one cost layer exp(-i g H_C).
    naive : independent CNOT ladder per Z-string, 2(|S|-1) CNOTs.
    walk  : terms grouped by a target qubit; parity on the target is moved
            from one string to the next by |S1 xor S2| CNOTs (greedy order),
            then uncomputed.  Gives a valid circuit and an upper bound."""
    multi = [frozenset(s) for s in terms if len(s) >= 2]
    naive = sum(2 * (len(s) - 1) for s in multi)
    groups = {}
    for s in multi:
        groups.setdefault(min(s), []).append(s)
    walk = 0
    for t, lst in groups.items():
        cur = frozenset([t])
        rem = list(lst)
        while rem:
            j = min(range(len(rem)), key=lambda i: len(cur ^ rem[i]))
            walk += len(cur ^ rem[j])
            cur = rem.pop(j)
        walk += len(cur) - 1          # uncompute back to the bare target
    n1 = sum(1 for s in terms if len(s) == 1)
    return naive, min(walk, naive), len(multi), n1


# ---------------------------------------------------------------- prior work baseline
def syndrome_local_exhaustive(code, post, K=8, mu=0.12):
    """Best possible result of the syndrome-local flip search (student draft):
    exhaustive search over K selected bits, accepted only if syndrome is zero."""
    H = code.H
    hard = (post < 0).astype(np.uint8)
    syn = (H.astype(np.int32) @ hard) & 1
    u = H[syn.astype(bool)].sum(axis=0).astype(float)
    cand = np.flatnonzero(u > 0)
    if cand.size < K:
        cand = np.arange(code.N)
    score = 2.5 * u - np.log1p(np.abs(post))
    S = cand[np.argsort(-score[cand])[:K]]
    P = get_pat(K)
    new = ((P.astype(np.int32) @ H[:, S].T.astype(np.int32)) & 1) ^ syn[None, :]
    rho = np.abs(post[S]); rho = np.clip(rho / (np.median(rho) + 1e-12), 0, 4)
    Cst = new.sum(1) + mu * (P @ rho)
    j = int(np.argmin(Cst))
    out = hard.copy()
    if new[j].sum() == 0:
        out[S] ^= P[j]
    return out
