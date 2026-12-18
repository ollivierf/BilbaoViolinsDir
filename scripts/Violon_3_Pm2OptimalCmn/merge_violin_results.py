#!/usr/bin/env python3
"""
merge_violin_results.py
=======================
Fusionne les 6 résultats per-violin en un seul fichier .npz
au format attendu par le reste du notebook.

Lancer après que tous les jobs du array soient terminés:
    python merge_violin_results.py --max_order 15

Produit:
    results/Cmn_{MAX_ORDER}_Optimization_Results.npz
    results/Optimal_Lambdas_Orders_{MAX_ORDER}.npz
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--max_order', type=int, default=15)
parser.add_argument('--results_dir', type=str, default='results')
parser.add_argument('--nb_violins', type=int, default=6)
args = parser.parse_args()

MAX_ORDER = args.max_order
RESULTS = os.path.abspath(args.results_dir)
FIGURES = os.path.join(RESULTS, 'Figures')
os.makedirs(FIGURES, exist_ok=True)

NbViol = args.nb_violins
NbSH_max = (MAX_ORDER + 1) ** 2

print(f"Merging {NbViol} violin results from {RESULTS}...")

# Fetch the violin IDs
try:
    num_violon_path = os.path.join(RESULTS, 'NumViolon.npz')
    violin_ids = np.load(num_violon_path)['NumViolon']
except Exception as e:
    print(f"Could not load NumViolon.npz: {e}")
    violin_ids = np.arange(NbViol)

# ── Charger et assembler ────────────────────────────────────
Torders = {}
Lambdas = {}
Kappas  = {}
Cmn_all = None
freqs   = None

missing = []
for v in range(NbViol):
    path = os.path.join(RESULTS, f'violin_{v}_optim_{MAX_ORDER}.npz')
    if not os.path.exists(path):
        missing.append(v)
        continue

    data = np.load(path, allow_pickle=True)
    v_id = str(violin_ids[v]) if v < len(violin_ids) else str(v)
    
    Torders[v_id] = data['orders']
    Lambdas[v_id] = data['lambdas']
    Kappas[v_id]  = data['kappas']

    if freqs is None:
        freqs = data['freqs']
        Nfreqs = len(freqs)
        Cmn_all = np.zeros((NbViol, NbSH_max, Nfreqs), dtype=complex)

    Cmn_all[v, :, :] = data['Cmn']
    vname = str(data['violin_name'])
    print(f"  Violin ID {v_id}: loaded OK (name in file: {vname})")
    del data

if missing:
    print(f"\n⚠ ATTENTION: violons manquants: {missing}")
    print("  Vérifier les logs SLURM correspondants.")
    if len(missing) == NbViol:
        print("  Aucun résultat trouvé. Abandon.")
        exit(1)

# ── Sauvegarder au format combiné ───────────────────────────
out = os.path.join(RESULTS, f'CmnO{MAX_ORDER}_Optimization_Results.npz')
np.savez(out,
         violin_ids=violin_ids,
         orders=Torders,
         lambdas=Lambdas,
         freqs=freqs,
         Cmn_all=Cmn_all)
print(f"Saved: {out}")

# ── Résumé ──────────────────────────────────────────────────
print(f"\nCmn_all shape: {Cmn_all.shape}")
print(f"Freq range: {freqs[0]:.0f} – {freqs[-1]:.0f} Hz ({Nfreqs} bins)")
for v in range(NbViol):
    if v not in missing:
        v_id = str(violin_ids[v]) if v < len(violin_ids) else str(v)
        print(f"  Violin ID {v_id}: orders {Torders[v_id].min()}-{Torders[v_id].max()}, "
              f"kappa {Kappas[v_id].min():.1e}-{Kappas[v_id].max():.1e}")

# ── Plotting ────────────────────────────────────────────────
if freqs is not None and len(missing) < NbViol:
    print("\nGenerating optimization parameters plot...")
    
    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    cm_plot = plt.get_cmap('gist_rainbow') 
    colors = [cm_plot(1.*i/NbViol) for i in range(NbViol)]

    for v in range(NbViol):
        if v in missing:
            continue
        v_id = str(violin_ids[v]) if v < len(violin_ids) else str(v)
        lbl = f"Violin ID: {v_id}"
        axs[0].loglog(freqs, Kappas[v_id], '-', linewidth=1.5, label=lbl, color=colors[v])
        axs[1].loglog(freqs, Lambdas[v_id], '-', linewidth=1.5, label=lbl, color=colors[v])
        axs[2].semilogx(freqs, Torders[v_id], '-', linewidth=1.5, label=lbl, color=colors[v])

    axs[0].set_ylabel(r'Condition Number $\kappa$')
    axs[0].set_title('Optimization Parameters vs Frequency')
    axs[0].grid(True, which='both', alpha=0.8)
    axs[0].set_ylim(bottom=1.0) # Condition number >= 1

    axs[1].set_ylabel(r'Regularization $\lambda$')
    axs[1].grid(True, which='both', alpha=0.8)

    axs[2].set_xlim(freqs[0], freqs[-1])
    axs[2].set_xlabel('Frequency (Hz)')
    axs[2].set_ylabel(r'Optimal SH Order $T$')
    axs[2].grid(True, which='both', alpha=0.8)
    axs[2].set_yticks(np.arange(0, MAX_ORDER + 2, 2))

    axs[0].legend(ncol=2, fontsize='small')

    plt.tight_layout()
    fig_path = os.path.join(FIGURES, f'Optimal_Parameters_{MAX_ORDER}.png')
    fig.savefig(fig_path)
    print(f"Saved figure: {fig_path}")

print("\n✓ Merge terminé. Les notebooks downstream peuvent charger les .npz normalement.")
