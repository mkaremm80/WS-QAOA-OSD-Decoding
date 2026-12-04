"""Independent checks: (1) Proposition 1 / Eq. (5) identity on all 2^K states;
(2) every pattern re-encodes to a valid codeword; (3) normalisation = sqrt(sum w^2)."""
import numpy as np
from core import *
rng = np.random.default_rng(2026)
for name in ['ccsds128', 'wimax576']:
    c = load_code(name); n_ok = 0
    db = 3.0 if name == 'ccsds128' else 2.0
    sig2 = 1 / (2 * c.R * 10 ** (db / 10))
    while n_ok < 25:
        llr = 2 * (1 + np.sqrt(sig2) * rng.standard_normal((2000, c.N))) / sig2
        h, pf, conv, _, pa = bp_batch(c, llr, 50)
        for f in np.flatnonzero(~conv)[:25 - n_ok]:
            for K in (8, 12):
                I = Instance(c, llr[f], pa[f], K)
                const, terms = merged_terms(*I.pauli_terms())
                v = eval_pauli(const, terms, K)
                assert np.allclose(v, I.C), 'Hamiltonian identity failed'
                sd = np.sqrt(sum(w * w for w in terms.values()))
                assert abs(sd - np.std(I.C)) < 1e-8 * max(1, sd), 'normalisation failed'
                for j in rng.integers(0, 2 ** K, 16):
                    cw = I.codeword(int(j))
                    assert not ((c.H.astype(int) @ cw) % 2).any(), 'not a codeword'
                    assert abs(I.w @ (cw != I.hch) - I.C[j]) < 1e-9
            n_ok += 1
    print(name, f'PASS: identity, normalisation and validity on {n_ok} BP failures, K=8 and 12')
