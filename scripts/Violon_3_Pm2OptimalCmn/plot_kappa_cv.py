#!/usr/bin/env python3
"""
plot_kappa_cv.py
================
For each violin (or a selected one), produce a two-panel figure:

  (a) Heatmap of log10 κ(N, f)  — condition number of the truncated HELS
      transfer matrix H_N  as a function of truncation order N and frequency.

  (b) Heatmap of CV(N, f)       — leave-one-out cross-validation score
      (minimum over λ, stored in Lcv_all) as a function of N and f.

In both panels the optimal order N*(f) is overlaid as a red curve.

Usage:
    python plot_kappa_cv.py --project_dir /path/to/project --max_order 15
    python plot_kappa_cv.py --project_dir /path/to/project --violin 0
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ── CLI ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--project_dir', type=str, default=None)
parser.add_argument('--max_order', type=int, default=15)
parser.add_argument('--violin', type=int, default=None,
                    help='If given, process only this violin index (0-based).')
args = parser.parse_args()

MAX_ORDER = args.max_order

if args.project_dir:
    PROJECT = os.path.abspath(args.project_dir)
else:
    cwd = os.path.abspath('.')
    for candidate in [cwd, os.path.join(cwd, '..'), os.path.join(cwd, '../..')]:
        if os.path.isdir(os.path.join(candidate, 'results')):
            PROJECT = os.path.abspath(candidate)
            break
    else:
        PROJECT = cwd

RESULTS = os.path.join(PROJECT, 'results')
FIGURES = os.path.join(RESULTS, 'Figures')
os.makedirs(FIGURES, exist_ok=True)

# ── Load shared Kappa (order × freq) ────────────────────────────────────────
hmax_path = os.path.join(RESULTS, 'ViolinHmaxEtKappa.npz')
if not os.path.exists(hmax_path):
    sys.exit(f"ERROR: {hmax_path} not found. Run run_single_violin_jasa.py first.")

kappa_data = np.load(hmax_path)
Kappa  = kappa_data['KappaH_max']   # (NTrO, Nfreqs)
freqs_k = kappa_data['freqs']        # (Nfreqs,)
TrO    = kappa_data['TrO']           # (NTrO,) = [0, 1, ..., MAX_ORDER]
print(f"Kappa shape: {Kappa.shape},  TrO: {TrO},  freqs: {freqs_k[[0,-1]]} Hz")

# Determine violin indices to process
violin_range = [args.violin] if args.violin is not None else range(6)


def _plot_one(v: int):
    path = os.path.join(RESULTS, f'violin_{v}_optim_{MAX_ORDER}.npz')
    if not os.path.exists(path):
        print(f"  [skip] {path} not found")
        return

    d      = np.load(path)
    freqs  = d['freqs']           # (Nfreqs,)
    Lcv    = d['Lcv_all']         # (Nfreqs, NTrO)  — min over λ per (f, N)
    orders = d['orders']          # (Nfreqs,)         — optimal N*(f)
    vname  = str(d['violin_name'])

    Nfreqs, NTrO = Lcv.shape

    # ── Align Kappa to violin freq axis (may differ if multiple runs) ────────
    if len(freqs_k) == Nfreqs and np.allclose(freqs_k, freqs, atol=1e-3):
        Kappa_v = Kappa           # (NTrO, Nfreqs)
    else:
        # Interpolate Kappa onto violin freq grid (log-linear)
        from scipy.interpolate import interp1d
        Kappa_v = np.zeros((NTrO, Nfreqs))
        for iN in range(NTrO):
            f_interp = interp1d(freqs_k, np.log10(Kappa[iN] + 1e-12),
                                bounds_error=False, fill_value='extrapolate')
            Kappa_v[iN] = 10 ** f_interp(freqs)

    logKappa = np.log10(np.maximum(Kappa_v, 1.0))  # (NTrO, Nfreqs)

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, (ax_k, ax_cv) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # Axis ticks: truncation orders 0..MAX_ORDER
    N_axis = TrO[:NTrO]           # (NTrO,) integer y-values
    # For pcolormesh we need cell edges
    N_edges = np.arange(NTrO + 1) - 0.5   # edges centred on integer N

    # Frequency edges (log)
    logf = np.log10(freqs)
    df   = np.diff(logf)
    logf_edges = np.concatenate([[logf[0] - df[0]/2],
                                  (logf[:-1] + logf[1:])/2,
                                  [logf[-1] + df[-1]/2]])
    F_edges = 10 ** logf_edges     # back to linear Hz for pcolormesh

    # ── Panel (a): log10 κ(N, f) ──────────────────────────────────────────
    Fmesh, Nmesh = np.meshgrid(F_edges, N_edges)
    im_k = ax_k.pcolormesh(Fmesh, Nmesh, logKappa,
                            cmap='plasma', shading='flat')
    ax_k.plot(freqs, orders, color='white', lw=1.5, ls='-',
              label='$N^*(f)$')
    ax_k.set_xscale('log')
    ax_k.set_xlim([freqs[0], freqs[-1]])
    ax_k.set_ylim([N_edges[0], N_edges[-1]])
    ax_k.set_ylabel('Truncation order $N$')
    ax_k.set_title(f'(a) Condition number $\\log_{{10}}\\,\\kappa(\\mathbf{{H}}_N, f)$ — Violin {vname}')
    ax_k.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=8))
    ax_k.legend(loc='upper left', fontsize=9, framealpha=0.6)
    ax_k.grid(True, which='both', color='white', ls=':', lw=0.4, alpha=0.5)
    ax_k.set_axisbelow(False)

    div_k = make_axes_locatable(ax_k)
    cax_k = div_k.append_axes('right', size='2%', pad=0.06)
    cb_k  = fig.colorbar(im_k, cax=cax_k)
    cb_k.set_label('$\\log_{10}\\,\\kappa$')

    # ── Panel (b): CV(N, f) heatmap ────────────────────────────────────────
    im_cv = ax_cv.pcolormesh(Fmesh, Nmesh, Lcv.T,
                              cmap='RdYlGn_r', shading='flat',
                              vmin=0, vmax=np.nanpercentile(Lcv, 95))
    ax_cv.plot(freqs, orders, color='magenta', lw=1.5, ls='-',
               label='$N^*(f)$')
    ax_cv.set_xscale('log')
    ax_cv.set_xlim([freqs[0], freqs[-1]])
    ax_cv.set_ylim([N_edges[0], N_edges[-1]])
    ax_cv.set_xlabel('Frequency (Hz)')
    ax_cv.set_ylabel('Truncation order $N$')
    ax_cv.set_title('(b) CV score $\\mathrm{CV}(N,f)$ (min over $\\lambda$)')
    ax_cv.yaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=8))
    ax_cv.legend(loc='upper left', fontsize=9, framealpha=0.6)
    ax_cv.grid(True, which='both', color='white', ls=':', lw=0.4, alpha=0.5)
    ax_cv.set_axisbelow(False)
    ax_cv.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda y, _: f'{y:g}'))

    div_cv = make_axes_locatable(ax_cv)
    cax_cv = div_cv.append_axes('right', size='2%', pad=0.06)
    cb_cv  = fig.colorbar(im_cv, cax=cax_cv)
    cb_cv.set_label('$\\mathrm{CV}(N,f)$')

    fig.tight_layout()
    outpath = os.path.join(FIGURES, f'Kappa_CV_violin_{v}_{MAX_ORDER}.png')
    fig.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


for v in violin_range:
    print(f"Processing violin {v} ...")
    _plot_one(v)

print("Done.")
