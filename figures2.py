"""Figures for the Scientific Reports manuscript (double-column width 7.0 in, single 3.4 in)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm as _norm
from na import na_bler

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
FIG = HERE / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.6,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
    'grid.color': '#cfcfcf', 'lines.linewidth': 1.1, 'lines.markersize': 4, 'legend.frameon': True,
    'legend.framealpha': 0.92, 'legend.edgecolor': '#bbbbbb', 'legend.handlelength': 2.3,
    'legend.borderpad': 0.35, 'legend.labelspacing': 0.25, 'axes.titlesize': 8.5,
})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#c98500', '#d55181', '#008300', '#4a3aa7', '#e34948'
INK, GRAY = '#1f1f1f', '#8a8a8a'

STY = {
    'BP':      dict(color=INK, ls='-', marker='o', mfc='white', label='BP (50 it.)'),
    'SYN8':    dict(color=GRAY, ls=':', marker='x', label='Syndrome-local flips, $K\\!=\\!8$ (exh.)'),
    'STD2_32': dict(color=YELLOW, ls='--', marker='v', mfc='white', label='Std. QAOA, $p\\!=\\!2$'),
    'PRI_32':  dict(color=AQUA, ls='--', marker='s', mfc='white', label='BP-marginal sampling'),
    'PRIL_33': dict(color=MAGENTA, ls='--', marker='<', mfc='white', label='BP-ranked list ($L\\!=\\!33$)'),
    'OSD1':    dict(color=GREEN, ls='-.', marker='s', ms=3.2, label='OSD-1 ($L\\!=\\!13$)'),
    'OSD2':    dict(color=VIOLET, ls='-.', marker='p', label='OSD-2 ($L\\!=\\!79$)'),
    'WS2_32':  dict(color=BLUE, ls='-', marker='^', label='WS-QAOA, $p\\!=\\!2$ (prop.)'),
    'LR6_32':  dict(color=ORANGE, ls='-', marker='D', ms=3.4, label='WS-QAOA, ramp $p\\!=\\!6$ (prop.)'),
    'EXH':     dict(color=INK, ls='--', marker=None, label='Exhaustive ($2^{12}$)'),
}


def wilson(k, n, z=1.96):
    k = np.asarray(k, float); n = np.asarray(n, float)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(FIG / f'{name}.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def bler_axes(ax, rows, methods, na=None, ylim=(1e-5, 1), errbars=True):
    db = np.array([r['EbN0'] for r in rows]); F = np.array([r['frames'] for r in rows])
    for m in methods:
        st = dict(STY[m]); lab = st.pop('label')
        k = np.array([r[m] for r in rows]); v = k / F
        ok = k > 0
        ax.semilogy(db[ok], v[ok], label=lab, **st)
        if errbars and m in ('BP', 'LR6_32', 'WS2_32', 'OSD1'):
            lo, hi = wilson(k[ok], F[ok])
            ax.vlines(db[ok], lo, hi, color=st['color'], lw=0.7)
    if na:
        x = np.linspace(db.min(), db.max(), 60)
        ax.semilogy(x, [na_bler(na[0], na[1], t) for t in x], color=GRAY, ls=(0, (6, 2, 1, 2)), lw=0.9, label='Normal approximation')
    ax.set_xlabel('$E_b/N_0$ (dB)'); ax.set_ylabel('BLER')
    ax.set_xlim(db.min(), db.max()); ax.set_ylim(*ylim)
    ax.grid(True, which='major'); ax.grid(True, which='minor', alpha=0.2)


def fig2():
    rows = json.load(open(RES / 'snr2_ccsds128_K12.json'))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bler_axes(ax, rows, ['BP', 'SYN8', 'STD2_32', 'PRI_32', 'OSD1', 'WS2_32', 'LR6_32', 'EXH'], na=(128, 64))
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), ncol=1, fontsize=7)
    save(fig, 'fig2_bler_ccsds')


def fig3():
    Ks = [12, 16, 20]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.55), sharey=False)
    for ax, K, tag in zip(axs, Ks, 'abc'):
        fn = RES / f'budget2_K{K}.json'
        if not fn.exists():
            continue
        d = json.load(open(fn)); c = d['counts']; n = d['n_fail']
        S = np.array([8, 16, 32, 64, 128, 256]); L = S + 1
        curves = [('PRIL', 'BP-ranked list (classical)', MAGENTA, '<', '--', [9, 17, 33, 65, 129, 257]),
                  ('PRI', 'BP-marginal sampling', AQUA, 's', '--', None),
                  ('STD2', 'Std. QAOA, $p\\!=\\!2$', YELLOW, 'v', '--', None),
                  ('WS2', 'WS-QAOA, $p\\!=\\!2$', BLUE, '^', '-', None),
                  ('WS4', 'WS-QAOA, $p\\!=\\!4$', VIOLET, 'o', '-', None),
                  ('LR6', 'WS-QAOA, ramp $p\\!=\\!6$', ORANGE, 'D', '-', None)]
        for m, lab, col, mk, ls, Ls in curves:
            if Ls is None:
                keys = [f'{m}_{s}' for s in S]; xs = L
            else:
                keys = [f'{m}_{l}' for l in Ls]; xs = np.array(Ls)
            if keys[0] not in c:
                continue
            ax.plot(xs, [c[k] / n for k in keys], color=col, marker=mk, ls=ls, mfc='white' if ls != '-' else col, ms=3.3, label=lab)
        for w, off in ((1, (3, 4)), (2, (-2, -11)), (3, (2, -11))):
            x = sum(int(np.math.comb(K, t)) if hasattr(np, 'math') else 0 for t in range(w + 1))
            from math import comb
            x = sum(comb(K, t) for t in range(w + 1))
            if x > 1500:
                continue
            ax.plot([x], [c[f'OSD{w}'] / n], marker='*', color=GREEN, ms=7.5, ls='none', zorder=5, mec='white', mew=0.4)
            ax.annotate(f'OSD-{w}', (x, c[f'OSD{w}'] / n), textcoords='offset points', xytext=off, fontsize=6.6,
                        ha='left' if off[0] > 0 else 'right')
        ax.axhline(c['EXH'] / n, color=INK, ls='--', lw=0.9)
        ax.set_xscale('log', base=2)
        ax.set_xticks([8, 32, 128, 512]); ax.set_xticklabels(['8', '32', '128', '512'])
        ax.set_xlim(7, 2600)
        lo = c['EXH'] / n
        ax.set_ylim(lo - 0.012, lo + 0.13)
        ax.set_xlabel('Re-encoded candidates, $L$')
        if K == 12:
            ax.set_ylabel('Residual failure rate')
        ax.set_title(f'({tag}) $K={K}$, $2^{{{K}}}$ patterns', loc='left')
        ax.grid(True, which='major')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=6, fontsize=6.4, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig3_budget')


def fig4():
    d = json.load(open(RES / 'budget2_K12.json')); pg = d['pg']
    w = np.array(pg['jstar_weight'])
    keep = w > 0
    items = [('STD2', 'Std. QAOA\n$p=2$', YELLOW), ('PRI', 'BP-marginal\nsampling', AQUA), ('WS1', 'WS-QAOA\n$p=1$', '#7fb0ea'),
             ('WS2', 'WS-QAOA\n$p=2$', BLUE), ('WS4', 'WS-QAOA\n$p=4$', VIOLET), ('LR8', 'WS ramp\n$p=8$', ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={'width_ratios': [1.25, 1]})
    data = [np.log10(np.maximum(np.array(pg[m])[keep], 1e-6)) for m, _, _ in items]
    parts = a.violinplot(data, showmedians=True, widths=0.8)
    for pc, (_, _, col) in zip(parts['bodies'], items):
        pc.set_facecolor(col); pc.set_edgecolor(col); pc.set_alpha(0.55)
    for k in ('cmedians', 'cmins', 'cmaxes', 'cbars'):
        parts[k].set_color(INK); parts[k].set_linewidth(0.7)
    a.axhline(np.log10(1 / 4096), color=GRAY, ls=':', lw=0.8)
    a.text(6.45, np.log10(1 / 4096) + 0.08, 'uniform $2^{-12}$', fontsize=6.3, ha='right', color=INK)
    a.set_xticks(range(1, len(items) + 1)); a.set_xticklabels([t for _, t, _ in items], fontsize=6.6)
    a.set_ylabel('$\\log_{10} p^\\star$'); a.set_ylim(-6.1, 0.2); a.grid(True, axis='y')
    a.set_title('(a)', loc='left')
    for m, lab, col in items:
        p = np.array(pg[m])[keep]
        sh = np.where(p >= 1 - 1e-12, 1, np.ceil(np.log(0.1) / np.log(np.maximum(1 - p, 1e-300))))
        sh = np.sort(np.minimum(sh, 1e7))
        b.step(sh, np.arange(1, len(sh) + 1) / len(sh), where='post', color=col, label=lab.replace('\n', ' '), lw=1.2)
    b.set_xscale('log'); b.set_xlim(1, 1e5); b.set_ylim(0, 1)
    b.axvline(32, color=GRAY, ls=':', lw=0.8); b.text(34, 0.03, '$S=32$', fontsize=6.5)
    b.set_xlabel('Shots for 90% success'); b.set_ylabel('Fraction of frames'); b.grid(True)
    b.legend(loc='lower right', fontsize=6.0); b.set_title('(b)', loc='left')
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig4_pstar')


def fig5():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6))
    Ks = []; rows = {}
    for K in (12, 16, 20):
        fn = RES / f'budget2_K{K}.json'
        if fn.exists():
            d = json.load(open(fn)); Ks.append(K); rows[K] = d
    ks0 = json.load(open(RES / 'ksweep_ccsds128.json'))['rows'] if (RES / 'ksweep_ccsds128.json').exists() else []
    for m, lab, col, mk, ls in [('OSD1', 'OSD-1 ($K\\!+\\!1$)', GREEN, 's', '-.'), ('PRIL_33', 'BP-ranked list, $L=33$', MAGENTA, '<', '--'),
                                ('PRI_32', 'BP-marginal sampling, $L=33$', AQUA, 's', '--'), ('WS2_32', 'WS-QAOA $p=2$, $L=33$', BLUE, '^', '-'),
                                ('WS4_32', 'WS-QAOA $p=4$, $L=33$', VIOLET, 'o', '-'), ('LR6_32', 'WS ramp $p=6$, $L=33$', ORANGE, 'D', '-'),
                                ('OSD2', 'OSD-2 ($1\\!+\\!K\\!+\\!\\binom{K}{2}$)', '#7a6fd0', 'p', '-.'), ('EXH', 'Exhaustive ($2^K$)', INK, None, '--')]:
        xs = [K for K in Ks if m in rows[K]['counts']]
        a.plot(xs, [rows[K]['counts'][m] / rows[K]['n_fail'] for K in xs], color=col, marker=mk, ls=ls,
               mfc='white' if ls == '--' and mk else col, label=lab)
    a.set_xticks(Ks); a.set_xlabel('Test-set size / qubits, $K$'); a.set_ylabel('Residual failure rate')
    a.grid(True); a.legend(fontsize=6.0, ncol=2, loc='upper right'); a.set_title('(a)', loc='left')
    yl = a.get_ylim(); a.set_ylim(yl[0], yl[1] + 0.06)
    an = json.load(open(RES / 'angles2_ccsds128.json'))
    ps = [p for p in (1, 2, 3, 4) if f'K12_WS{p}' in an]
    b.plot(ps, [an[f'K12_WS{p}'][2] for p in ps], color=BLUE, marker='^', label='Trained angles ($2p$ parameters)')
    pl = [p for p in (4, 6, 8) if f'K12_LR{p}' in an]
    b.plot(pl, [an[f'K12_LR{p}'][2] for p in pl], color=ORANGE, marker='D', label='Linear ramp (2 parameters)')
    if 'K16_transfer_WS1' in an:
        pt = [p for p in (1, 2, 3) if f'K16_WS{p}' in an]
        b.plot(pt, [an[f'K16_WS{p}'][2] for p in pt], color=BLUE, ls=':', marker='^', mfc='white', label='$K=16$, retrained')
        b.plot([1, 2, 3, 4], [an[f'K16_transfer_WS{p}'] for p in (1, 2, 3, 4)], color=GRAY, ls='--', marker='x', label='$K=16$, angles from $K=12$')
    b.axhline(np.log(1 / 4096), color=GRAY, ls=':', lw=0.8)
    b.text(8, np.log(1 / 4096) + 0.15, 'uniform, $K=12$', fontsize=6.3, ha='right')
    b.set_xlabel('Layers, $p$'); b.set_ylabel('Mean $\\ln p^\\star$ (training set)'); b.grid(True)
    b.legend(fontsize=6.2, loc='center right'); b.set_title('(b)', loc='left'); b.set_xticks(range(1, 9))
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig5_scaling')


def fig6():
    d = json.load(open(RES / 'fullcode.json')); c = d['counts']; n = d['n_test']; vf = d['valid_fraction']
    labels = ['Full-code, std., $p=1$', 'Full-code, std., $p=2$', 'Full-code, WS, $p=1$', 'Full-code, WS, $p=2$', 'Proposed, $K=6$', 'Proposed, $K=8$']
    keys = ['FC_STD1', 'FC_STD2', 'FC_WS1', 'FC_WS2', 'PROP_WS2_K6', 'PROP_WS2_K8']
    qubits = [16, 16, 16, 16, 6, 8]
    valid = [vf.get(k, np.nan) for k in keys[:4]] + [1.0, 1.0]
    fail = [c[k] / n for k in keys]
    cols = [YELLOW, YELLOW, AQUA, AQUA, BLUE, ORANGE]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.75))
    x = np.arange(len(keys))
    for ax, vals, yl, t in zip(axs, (qubits, valid, fail), ('Qubits', 'Valid-codeword shots', 'Residual failure rate'), 'abc'):
        ax.bar(x, vals, color=cols, edgecolor='white', width=0.72)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.2, rotation=35, ha='right', rotation_mode='anchor')
        ax.set_ylabel(yl); ax.grid(True, axis='y'); ax.set_title(f'({t})', loc='left')
        for xi, v in zip(x, vals):
            ax.text(xi, v, f'{v:.2f}' if v < 2 else f'{int(v)}', ha='center', va='bottom', fontsize=6.0)
        ax.set_xlim(-0.6, len(keys) - 0.4)
    axs[2].axhline(c['ML'] / n, color=INK, ls='--', lw=0.9); axs[2].text(-0.4, c['ML'] / n + 0.01, 'ML', fontsize=6.5, va='bottom', ha='left')
    axs[1].axhline(d['valid_fraction_uniform'], color=GRAY, ls=':', lw=0.8)
    axs[1].set_ylim(0, 1.12)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'fig6_fullcode')


def fig7():
    hw = json.load(open(RES / 'hw_resources.json'))
    nz = json.load(open(RES / 'noise_ccsds128_K12.json')) if (RES / 'noise_ccsds128_K12.json').exists() else None
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.9), gridspec_kw={'width_ratios': [1.0, 1.05, 1.05]})
    a = axs[0]; Ks = [6, 8, 10, 12]
    for p, mk in ((1, 'o'), (2, 's')):
        a.semilogy(Ks, [hw[f'fake_torino_K{K}_p{p}']['cx_alltoall'] for K in Ks], color=BLUE, marker=mk, ls='-', label=f'All-to-all, $p={p}$')
        a.semilogy(Ks, [hw[f'fake_torino_K{K}_p{p}']['twoq_routed'] for K in Ks], color=ORANGE, marker=mk, ls='--', mfc='white', label=f'Heavy-hex (Torino), $p={p}$')
    a.set_xticks(Ks); a.set_xlabel('Qubits, $K$'); a.set_ylabel('Two-qubit gates'); a.grid(True, which='both', alpha=0.5)
    a.legend(fontsize=5.9); a.set_title('(a)', loc='left')
    b = axs[1]
    if nz:
        c = nz['counts']; n = nz['n_fail']; e2 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
        for m, col, mk, lab in (('WS1', BLUE, '^', 'WS-QAOA, $p=1$'), ('WS2', ORANGE, 'D', 'WS-QAOA, $p=2$')):
            b.semilogx(e2, [c[f'{m}_{e:g}'] / n for e in e2], color=col, marker=mk, label=lab, ms=3.4)
        b.axhline(c['PRI_0'] / n, color=AQUA, ls='--', lw=0.9, label='BP-marginal sampling')
        b.axhline(c['OSD1'] / n, color=GREEN, ls='-.', lw=0.9, label='OSD-1')
        b.axhline(c['EXH'] / n, color=INK, ls='--', lw=0.8, label='Exhaustive')
        b.set_xlabel('Two-qubit error rate, $\\epsilon_2$'); b.set_ylabel('Residual failure rate')
        b.grid(True); b.legend(fontsize=5.9, loc='upper left'); b.set_title('(b)', loc='left'); b.set_ylim(0.13, 0.42)
    cpath = RES / 'hw_noisy_K8.json'
    if cpath.exists():
        d = json.load(open(cpath)); c = d['counts']; n = d['n']
        names = [('PRI', 'BP-marginal sampling', AQUA), ('OSD1', 'OSD-1', GREEN), ('STD1_ideal', 'Std. $p=1$, ideal', YELLOW), ('STD1_dev', 'Std. $p=1$, Torino', YELLOW),
                 ('WS1_ideal', 'WS $p=1$, ideal', BLUE), ('WS1_dev', 'WS $p=1$, Torino', BLUE), ('WS2_ideal', 'WS $p=2$, ideal', ORANGE), ('WS2_dev', 'WS $p=2$, Torino', ORANGE)]
        x = np.arange(len(names))
        cc = axs[2]
        vals = [c[k] / n for k, _, _ in names]
        bars = cc.bar(x, vals, color=[col for _, _, col in names], edgecolor='white', width=0.75)
        for bar, (k, _, _) in zip(bars, names):
            if k.endswith('_dev'):
                bar.set_hatch('////'); bar.set_alpha(0.75)
        cc.axhline(c['EXH'] / n, color=INK, ls='--', lw=0.8)
        cc.set_xticks(x); cc.set_xticklabels([t for _, t, _ in names], fontsize=6.0, rotation=40, ha='right', rotation_mode='anchor')
        cc.set_ylabel('Residual failure rate'); cc.grid(True, axis='y'); cc.set_title('(c) $K=8$, device noise', loc='left')
        cc.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout(w_pad=0.7)
    save(fig, 'fig7_hardware')


def fig8():
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.75))
    specs = [('snr2_nr160_K12.json', '(a) 5G NR BG2 (160,80), AWGN', (160, 80)), ('snr2_wimax576_K12.json', '(b) WiMAX (576,288), AWGN', None),
             ('snr2_ccsds128_K12_ray.json', '(c) CCSDS (128,64), Rayleigh', None)]
    for ax, (fn, t, na) in zip(axs, specs):
        if not (RES / fn).exists():
            continue
        rows = json.load(open(RES / fn))
        bler_axes(ax, rows, ['BP', 'PRI_32', 'OSD1', 'WS2_32', 'LR6_32', 'EXH'], na=na, ylim=(1e-6, 1) if 'ray' in fn else (1e-5, 1))
        ax.set_title(t, loc='left', fontsize=7.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=7, fontsize=6.4, columnspacing=1.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'fig8_other')


if __name__ == '__main__':
    for name in (sys.argv[1:] or ['fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7', 'fig8']):
        try:
            globals()[name]()
            print('ok', name)
        except FileNotFoundError as e:
            print('missing data for', name, e)


# ---------------------------------------------------------------- single-column versions (IEEE revision)
def fig2_col():
    rows = json.load(open(RES / 'snr2_ccsds128_K12.json'))
    fig, ax = plt.subplots(figsize=(3.45, 3.55))
    bler_axes(ax, rows, ['BP', 'SYN8', 'STD2_32', 'PRI_32', 'OSD1', 'WS2_32', 'LR6_32', 'EXH'], na=(128, 64))
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=5.9, columnspacing=0.7, handlelength=2.0)
    save(fig, 'fig2_bler_ccsds_col')


def fig3_rev():
    from math import comb
    Ks = [12, 16, 20]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6))
    S = np.array([8, 16, 32, 64, 128, 256]); Lq = S + 1; Lc = [9, 17, 33, 65, 129, 257]
    curves = [('PRIL', 'BP-ranked list', MAGENTA, '<', '--', True), ('BEAM', 'Beam search', GRAY, 'x', '--', True),
              ('BF', 'Best-first search', '#2e8b57', 'v', '--', True),
              ('MH', 'Metropolis search', '#7a6fd0', '+', ':', True), ('CE', 'Cross-entropy', '#a0522d', '1', ':', True),
              ('SA', 'Simulated annealing', '#b8860b', '2', ':', True),
              ('PRI', 'BP-marginal sampling', AQUA, 's', '--', False),
              ('WS2', 'WS-QAOA, $p\\!=\\!2$', BLUE, '^', '-', False), ('WS4', 'WS-QAOA, $p\\!=\\!4$', VIOLET, 'o', '-', False),
              ('LR6', 'WS-QAOA, ramp $p\\!=\\!6$', ORANGE, 'D', '-', False)]
    for ax, K, tag in zip(axs, Ks, 'abc'):
        d = json.load(open(RES / f'budget3m_K{K}.json')); c = dict(d['counts']); n = d['n_fail']
        c.update(json.load(open(RES / f'budget3x_K{K}.json'))['counts'])
        for m, lab, col, mk, ls, cls in curves:
            xs = np.array(Lc) if cls else Lq
            keys = [f'{m}_{l}' for l in Lc] if cls else [f'{m}_{s}' for s in S]
            if keys[0] not in c:
                continue
            k = np.array([c[x] for x in keys]); v = k / n
            ax.plot(xs, v, color=col, marker=mk, ls=ls, mfc='white' if ls != '-' else col, ms=3.2, lw=1.0, label=lab)
        for w, off in ((1, (3, 4)), (2, (-2, -11)), (3, (2, -11))):
            x = sum(comb(K, t) for t in range(w + 1))
            if x > 1500:
                continue
            ax.plot([x], [c[f'OSD{w}'] / n], marker='*', color=GREEN, ms=7.5, ls='none', zorder=5, mec='white', mew=0.4)
            ax.annotate(f'OSD-{w}', (x, c[f'OSD{w}'] / n), textcoords='offset points', xytext=off, fontsize=6.5,
                        ha='left' if off[0] > 0 else 'right')
        ax.axhline(c['EXH'] / n, color=INK, ls='--', lw=0.9)
        ax.set_xscale('log', base=2); ax.set_xticks([8, 32, 128, 512]); ax.set_xticklabels(['8', '32', '128', '512'])
        ax.set_xlim(7, 2600); lo = c['EXH'] / n; ax.set_ylim(lo - 0.015, lo + 0.14)
        ax.set_xlabel('Re-encoded candidates, $L$')
        if K == 12:
            ax.set_ylabel('Residual failure rate')
        ax.set_title(f'({tag}) $K={K}$, {n} frames', loc='left')
        ax.grid(True, which='major')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=6.4, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig3_budget_rev')


def fig5_col():
    fig, a = plt.subplots(figsize=(3.45, 2.75))
    Ks = [12, 16, 20]; rows = {K: json.load(open(RES / f'budget3m_K{K}.json')) for K in Ks}
    for m, lab, col, mk, ls in [('OSD1', 'OSD-1 ($K\\!+\\!1$)', GREEN, 's', '-.'), ('PRIL_33', 'BP-ranked list', MAGENTA, '<', '--'),
                                ('BEAM_33', 'Beam search', GRAY, 'x', '--'), ('WS2_32', 'WS-QAOA $p=2$', BLUE, '^', '-'),
                                ('WS4_32', 'WS-QAOA $p=4$', VIOLET, 'o', '-'), ('LR6_32', 'WS ramp $p=6$', ORANGE, 'D', '-'),
                                ('OSD2', 'OSD-2 ($1\\!+\\!K\\!+\\!\\binom{K}{2}$)', '#7a6fd0', 'p', '-.'), ('EXH', 'Exhaustive ($2^K$)', INK, None, '--')]:
        k = np.array([rows[K]['counts'][m] for K in Ks]); n = np.array([rows[K]['n_fail'] for K in Ks])
        a.plot(Ks, k / n, color=col, marker=mk, ls=ls, mfc='white' if ls == '--' and mk else col, label=lab, ms=3.4)
    a.set_xticks(Ks); a.set_xlabel('Test-set size / qubits, $K$'); a.set_ylabel('Residual failure rate')
    a.grid(True); a.legend(fontsize=5.7, ncol=2, loc='upper right', columnspacing=0.6)
    yl = a.get_ylim(); a.set_ylim(yl[0], yl[1] + 0.05)
    save(fig, 'fig5_scaling_col')


def fig5b_supp():
    fig, b = plt.subplots(figsize=(3.6, 2.6))
    an = json.load(open(RES / 'angles2_ccsds128.json'))
    ps = [1, 2, 3, 4]
    b.plot(ps, [an[f'K12_WS{p}'][2] for p in ps], color=BLUE, marker='^', label='Trained angles ($2p$ parameters)')
    pl = [4, 6, 8]
    b.plot(pl, [an[f'K12_LR{p}'][2] for p in pl], color=ORANGE, marker='D', label='Linear ramp (2 parameters)')
    b.plot([1, 2, 3], [an[f'K16_WS{p}'][2] for p in (1, 2, 3)], color=BLUE, ls=':', marker='^', mfc='white', label='$K=16$, retrained')
    b.plot([1, 2, 3, 4], [an[f'K16_transfer_WS{p}'] for p in (1, 2, 3, 4)], color=GRAY, ls='--', marker='x', label='$K=16$, angles from $K=12$')
    b.set_xlabel('Layers, $p$'); b.set_ylabel('Mean $\\ln p^\\star$ (training frames)'); b.grid(True)
    b.legend(fontsize=6.2, loc='lower right'); b.set_xticks(range(1, 9))
    save(fig, 'figS3_depth')
