#!/usr/bin/env python3
"""
merge_violin_results.py
=======================
Fusionne les 6 résultats per-violin en un seul fichier .npz
au format attendu par le reste du notebook.

Lancer après que tous les jobs du array soient terminés:
    python merge_violin_results.py --max_order 15

Produit:
    results/CmnO15_Optimization_Results.npz
    results/Optimal_Lambdas_Orders_O15.npz
"""

import argparse
import os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--max_order', type=int, default=15)
parser.add_argument('--results_dir', type=str, default='../results')
parser.add_argument('--nb_violins', type=int, default=6)
args = parser.parse_args()

MAX_ORDER = args.max_order
RESULTS = os.path.abspath(args.results_dir)
NbViol = args.nb_violins
NbSH_max = (MAX_ORDER + 1) ** 2

print(f"Merging {NbViol} violin results from {RESULTS}...")

# ── Charger et assembler ────────────────────────────────────
Torders = {}
Lambdas = {}
Kappas  = {}
Cmn_all = None
freqs   = None

missing = []
for v in range(NbViol):
    path = os.path.join(RESULTS, f'violin_{v}_optim_O{MAX_ORDER}.npz')
    if not os.path.exists(path):
        missing.append(v)
        continue

    data = np.load(path, allow_pickle=True)
    Torders[v] = data['orders']
    Lambdas[v] = data['lambdas']
    Kappas[v]  = data['kappas']

    if freqs is None:
        freqs = data['freqs']
        Nfreqs = len(freqs)
        Cmn_all = np.zeros((NbViol, NbSH_max, Nfreqs), dtype=complex)

    Cmn_all[v, :, :] = data['Cmn']
    vname = str(data['violin_name'])
    print(f"  Violin {v} ({vname}): loaded OK")
    del data

if missing:
    print(f"\n⚠ ATTENTION: violons manquants: {missing}")
    print("  Vérifier les logs SLURM correspondants.")
    if len(missing) == NbViol:
        print("  Aucun résultat trouvé. Abandon.")
        exit(1)

# ── Sauvegarder au format combiné ───────────────────────────
# Format 1: identique à Optimal_Lambdas_Orders_O{MAX_ORDER}.npz
out1 = os.path.join(RESULTS, f'Optimal_Lambdas_Orders_O{MAX_ORDER}.npz')
np.savez(out1,
         orders=Torders,
         lambdas=Lambdas,
         kappas=Kappas,
         freqs=freqs)
print(f"\nSaved: {out1}")

# Format 2: identique à CmnO{MAX_ORDER}_Optimization_Results.npz
out2 = os.path.join(RESULTS, f'CmnO{MAX_ORDER}_Optimization_Results.npz')
np.savez(out2,
         orders=Torders,
         lambdas=Lambdas,
         freqs=freqs,
         Cmn_all=Cmn_all)
print(f"Saved: {out2}")

# ── Résumé ──────────────────────────────────────────────────
print(f"\nCmn_all shape: {Cmn_all.shape}")
print(f"Freq range: {freqs[0]:.0f} – {freqs[-1]:.0f} Hz ({Nfreqs} bins)")
for v in range(NbViol):
    if v not in missing:
        print(f"  Violin {v}: orders {Torders[v].min()}-{Torders[v].max()}, "
              f"kappa {Kappas[v].min():.1e}-{Kappas[v].max():.1e}")

print("\n✓ Merge terminé. Les notebooks downstream peuvent charger les .npz normalement.")
