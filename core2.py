"""Extensions for the journal version.
- fast cost evaluation by Walsh-Hadamard transform (K up to ~22)
- punctured codes (5G NR BG2)
- classical baselines: OSD-w for any w, prior-ranked top-L list
- QAOA schedules: trained angles or linear ramp
"""
import itertools
import numpy as np
from core import *            # noqa: F401,F403
import core as _c

# ---------------------------------------------------------------- 5G NR BG2
def nr_bg2(Z=8, E=None):
    """5G NR base graph 2, lifting size Z (set index from 38.212 Table 5.3.2-1).
    Returns H (rows needed for E transmitted bits) and punctured columns."""
    sets = [[2, 4, 8, 16, 32, 64, 128, 256], [3, 6, 12, 24, 48, 96, 192, 384], [5, 10, 20, 40, 80, 160, 320],
            [7, 14, 28, 56, 112, 224], [9, 18, 36, 72, 144, 288], [11, 22, 44, 88, 176, 352], [13, 26, 52, 104, 208],
            [15, 30, 60, 120, 240]]
    ils = [i for i, s in enumerate(sets) if Z in s][0]
    rows = []
    cur = None
    for line in open(HERE / '5G_bg2.csv').read().splitlines()[2:]:
        f = [x.strip() for x in line.split(';')]
        if len(f) < 10 or f[1] == '':
            continue
        if f[0] != '':
            cur = int(f[0])
        rows.append((cur, int(f[1]), int(f[2 + ils])))
    kb = 10
    if E is None:
        E = 2 * kb * Z
    ncols = (E + 2 * Z + Z - 1) // Z          # transmitted + 2Z punctured, in base columns
    nrows = ncols - kb
    H = np.zeros((nrows * Z, ncols * Z), np.uint8)
    I = np.eye(Z, dtype=np.uint8)
    for r, c, v in rows:
        if r < nrows and c < ncols:
            H[r * Z:(r + 1) * Z, c * Z:(c + 1) * Z] = np.roll(I, v % Z, axis=1)
    punct = np.arange(2 * Z)
    return H, punct


def load_code2(name):
    if name == 'nr160':
        H, punct = nr_bg2(8, 160)
        c = Code(H, '5G NR BG2 (160,80)')
        c.punct = punct
        c.Rtx = c.k / (c.N - len(punct))
        return c
    c = load_code(name)
    c.punct = np.array([], int)
    c.Rtx = c.R
    return c


def channel(code, db, F, rng):
    Rt = getattr(code, 'Rtx', code.R)
    sig2 = 1 / (2 * Rt * 10 ** (db / 10))
    y = 1 + np.sqrt(sig2) * rng.standard_normal((F, code.N))
    llr = 2 * y / sig2
    p = getattr(code, 'punct', np.array([], int))
    if len(p):
        llr[:, p] = 0.0
    return llr


def channel_rayleigh(code, db, F, rng):
    """Fast (i.i.d.) Rayleigh fading, perfect CSI at the receiver."""
    Rt = getattr(code, 'Rtx', code.R)
    sig2 = 1 / (2 * Rt * 10 ** (db / 10))
    a = np.sqrt(0.5 * (rng.standard_normal((F, code.N)) ** 2 + rng.standard_normal((F, code.N)) ** 2))
    y = a + np.sqrt(sig2) * rng.standard_normal((F, code.N))
    llr = 2 * a * y / sig2
    p = getattr(code, 'punct', np.array([], int))
    if len(p):
        llr[:, p] = 0.0
    return llr


# ---------------------------------------------------------------- fast cost
def fwht(a):
    a = a.copy()
    n = a.size
    h = 1
    while h < n:
        b = a.reshape(-1, 2, h)
        x = b[:, 0, :].copy()
        b[:, 0, :] += b[:, 1, :]
        b[:, 1, :] = x - b[:, 1, :]
        h *= 2
    return a


class FastInstance:
    """Same object as core.Instance, but the 2^K cost vector is built with a
    Walsh-Hadamard transform of the Pauli-Z coefficients (O(K 2^K))."""

    def __init__(self, code, llr_ch, post, K):
        rel = np.abs(post)
        hb = (post < 0).astype(np.uint8)
        mrb, piv, A, c0 = osd_space(code, rel, hb)
        self.K = K; self.code = code
        self.T = mrb[:K]; self.piv = piv; self.c0 = c0
        self.AT = A[:, :K].astype(np.uint8)
        self.w = np.abs(llr_ch)
        self.hch = (llr_ch < 0).astype(np.uint8)
        self.pflip = 1.0 / (1.0 + np.exp(np.minimum(np.abs(post[self.T]), 50)))
        rest = np.setdiff1d(np.arange(code.N), np.r_[self.T, piv])
        self.D0 = float(self.w[rest] @ (c0[rest] != self.hch[rest]))
        bits = (1 << np.arange(K)).astype(np.int64)
        mpiv = self.AT.astype(np.int64) @ bits
        spiv = 1.0 - 2.0 * (c0[piv] ^ self.hch[piv])
        st = 1.0 - 2.0 * (c0[self.T] ^ self.hch[self.T])
        a = np.zeros(1 << K)
        a[0] = self.D0 + self.w[piv].sum() / 2 + self.w[self.T].sum() / 2
        np.add.at(a, mpiv, -self.w[piv] / 2 * spiv)
        np.add.at(a, bits, -self.w[self.T] / 2 * st)
        self.coef = a
        self.C = fwht(a)

    def bits(self, idx):
        return ((int(idx) >> np.arange(self.K)) & 1).astype(np.uint8)

    def codeword(self, idx):
        e = self.bits(idx)
        c = self.c0.copy()
        c[self.T] ^= e
        c[self.piv] ^= ((self.AT.astype(np.int32) @ e) & 1).astype(np.uint8)
        return c

    def is_error(self, idx):
        return bool(self.codeword(idx).any())

    def terms(self):
        """merged non-identity Pauli strings {support tuple: weight}"""
        nz = np.flatnonzero(np.abs(self.coef) > 1e-12)
        out = {}
        for m in nz:
            if m == 0:
                continue
            out[tuple(np.flatnonzero((m >> np.arange(self.K)) & 1))] = float(self.coef[m])
        return out


_OSDSET = {}


def osd_set(K, w):
    if (K, w) not in _OSDSET:
        idx = [0]
        for t in range(1, w + 1):
            for comb in itertools.combinations(range(K), t):
                idx.append(sum(1 << q for q in comb))
        _OSDSET[(K, w)] = np.array(idx, np.int64)
    return _OSDSET[(K, w)]


def log_prior(prior, eps=0.0):
    c = np.clip(prior, eps, 1 - eps)
    lp = np.zeros(1)
    for q in range(len(c)):
        lp = np.concatenate([lp + np.log(1 - c[q]), lp + np.log(c[q])])
    return lp


def prior_list(prior, L):
    lp = log_prior(prior)
    if L >= lp.size:
        return np.arange(lp.size)
    idx = np.argpartition(-lp, L - 1)[:L]
    return idx


def ramp(p, dg, db):
    l = np.arange(1, p + 1)
    return dg * l / p, db * (1 - (l - 1) / p)


def ws_probs(I, gam, bet, eps=0.15):
    return qaoa_probs(I.C, gam, bet, prior=I.pflip, eps=eps)


def std_probs(I, gam, bet):
    return qaoa_probs(I.C, gam, bet)


def p_ground(I, probs):
    return float(probs[int(np.argmin(I.C))])


# ---------------------------------------------------------------- faster statevector QAOA
def _layer(psi, Us, K):
    a = psi.reshape([2] * K)              # axis 0 <-> qubit K-1 (little endian index)
    for q in range(K):
        ax = K - 1 - q
        a = np.moveaxis(np.tensordot(Us[q], a, axes=([1], [ax])), 0, ax)
    return np.ascontiguousarray(a).reshape(-1)


def qaoa_probs2(C, gammas, betas, prior=None, eps=0.15):
    K = int(round(np.log2(len(C))))
    Cn = norm_cost(C)
    if prior is None:
        psi = np.full(1 << K, 1 / np.sqrt(1 << K), complex)
        Ulay = [[rx(2 * b)] * K for b in betas]
    else:
        c = np.clip(prior, eps, 1 - eps)
        th = 2 * np.arcsin(np.sqrt(c))
        psi = np.zeros(1 << K, complex); psi[0] = 1.0
        psi = _layer(psi, [ry(t) for t in th], K)
        Ulay = [[ry(th[q]) @ rz(-2 * b) @ ry(-th[q]) for q in range(K)] for b in betas]
    for g, U in zip(gammas, Ulay):
        psi = psi * np.exp(-1j * g * Cn)
        psi = _layer(psi, U, K)
    pr = np.abs(psi) ** 2
    return pr / pr.sum()


def ws_probs(I, gam, bet, eps=0.15):
    return qaoa_probs2(I.C, gam, bet, prior=I.pflip, eps=eps)


def std_probs(I, gam, bet):
    return qaoa_probs2(I.C, gam, bet)
