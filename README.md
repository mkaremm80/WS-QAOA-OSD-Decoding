# Warm-Started QAOA for Ordered-Statistics Decoding of Short LDPC Codes

Code and data for the paper:

> M. Abdelaziz and W. Mehany, "Warm-Started QAOA for Ordered-Statistics Decoding of Short LDPC Codes," submitted to *Scientific Reports*.

This repository reproduces every figure, table and number in the paper and its Supplementary Information. All quantum results are classical simulations (exact statevector, or Qiskit Aer with a fake IBM backend). No physical quantum processor was used.

## Software

Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib, Qiskit 2.5, Qiskit Aer 0.17, qiskit-ibm-runtime 0.50 (FakeTorino and FakeFez backends).

```
pip install -r requirements.txt
```

## Files

| File | Content |
|---|---|
| `core.py` | Codes (alist reader), BP (flooding sum-product, log domain), OSD space (Gaussian elimination), statevector QAOA |
| `core2.py` | 5G NR BG2 construction, AWGN/Rayleigh channels, fast cost by Walsh–Hadamard transform, OSD-w sets, BP-ranked list, linear ramp |
| `classical.py` | Metropolis, beam and cross-entropy searches |
| `classical2.py` | Best-first and simulated-annealing searches |
| `verify.py` | Checks Proposition 1 on all 2^K states, re-encoding validity and the normalization |
| `hw.py` | Qiskit circuits, check against the statevector model, transpiled resources, device-noise runs |
| `CCSDS_64_128.alist`, `WIMAX_288_576.alist`, `5G_bg2.csv` | Parity-check matrices (AFF3CT database) and BG2 shift table (Sionna) |
| `results/*.json` | Raw results, including per-frame error flags for all paired tests |

BP details: phi(x) = -ln tanh(x/2) with x clipped to [1e-9, 35], messages clipped to ±60, no damping, syndrome check after every iteration, I_max = 50, averaged posterior over the 50 iterations for BP failures. Gaussian elimination: columns in increasing |L̄|, first available row with a one as pivot.

## Commands, outputs and seeds

Figure and table numbers follow the *Scientific Reports* version of the paper. "Supp." means the Supplementary Information.

| Result in the paper | Command | Output | Seeds |
|---|---|---|---|
| Proposition 1 checks | `python verify.py`, `python hw.py check` | console | 2026, 1 |
| Angles (Table 2), depth (Supp. Fig. S1) | `python train2.py base`, `python train2.py k16` | `angles2_ccsds128.json` | training frames 101, K=16 set 202 |
| Training without the OSD-0 condition (Methods) | `python train_all.py` | `train_all.json` | 606, test 909+10·dB, shots 11 |
| Classical tuning (Supp. Table S1) | `python tune_classical.py`, `python tune_classical2.py` | `tune_classical*.json` | 101 |
| BLER curves (Figs. 2 and 7) | `python exp2.py snr ccsds128 12`, `... nr160 12`, `... wimax576 12`, `... ccsds128 12 rayleigh` | `snr2_*.json` | 2024 (channel), 2025 (shots) |
| Equal budget at 3 dB (Figs. 3, 4 and 5, Supp. Table S3) | `python exp2.py budget3 K n` (K=12: 2000, K=16: 1000, K=20: 800 in two parts), then `python add_baselines.py K` | `budget3m_K*.json`, `budget3x_K*.json` | frames 77, shots 78+K, classical 5000+K and 7000+K |
| Paired tests (Supp. Table S2) | `python stats_rev.py`, `python stats_rev3.py` | `stats_rev.json`, `stats_rev3.json` | – |
| Other SNRs and codes (Table 1) | `python budget4.py ccsds128 2.5 1000 2501`, `... ccsds128 3.5 1000 3501`, `... nr160 2.5 1000 2601`, `... wimax576 2.0 1000 2001`, then `python make_tab_other.py` | `budget4_*.json` | as given, +1 shots, +2 classical |
| Robustness of fixed angles (Supp. Table S6) | `python exp2.py robust` | `robust.json` | 303, 404, test 909+10·dB |
| Clipping ε (Supp. Table S4) | `python eps_sweep.py` | `eps_sweep.json` | in script |
| Full-code example (Supp. Fig. S2) | `python fullcode.py` | `fullcode.json` | code 7, frames 5, shots 9 |
| Resources (Supp. Table S5, Fig. 6a) | `python hw.py resources` | `hw_resources.json` | transpiler 11 |
| Depolarizing model (Fig. 6b) | `python sim.py noise ccsds128 12 3.0` | `noise_ccsds128_K12.json` | 99 |
| Device noise (Fig. 6c) | `python hw.py noisy 8` (two parts), `python merge_hw.py` | `hw_noisy_K8.json` | frames 3, simulator 5, shots 4 |
| Circuit duration (Discussion) | `python latency.py` | `latency_check.json` (= `latency_estimate.json`) | transpiler 11 |
| Syndrome-local baseline, BP ordering check | `python sim.py ablation ccsds128 12 3.0` | `ablation_ccsds128_K12.json` | 31 |
| Normal approximation curve | `na.py` (imported by `figures2.py`) | – | – |
| All figures | `python -c "import figures2 as f; f.fig2_col(); f.fig3_rev(); f.fig4(); f.fig5_col(); f.fig5b_supp(); f.fig6(); f.fig7(); f.fig8()"` | `figures/` | – |

Note: the function names in `figures2.py` follow an earlier numbering of the figures; the table above gives the numbers used in the paper.

Counting rule: L is the number of re-encoded candidates, including the OSD-0 word. A repeated shot counts again in L. For samplers, the first S of 512 nested draws are used, so curves for different S are consistent.

## License

The code is released under the MIT License (see `LICENSE`). The parity-check matrices come from the AFF3CT database and the BG2 shift table from Sionna; please cite those projects if you reuse these files.

## Citation

If you use this code, please cite the paper above.
