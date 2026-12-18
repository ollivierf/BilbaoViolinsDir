#!/usr/bin/env python3
"""
run_single_violin.py
====================
Traite UN violon (optimisation ordre/lambda + calcul Cmn).
Appelé par le job array SLURM avec --violin <index>.

Usage:
    python run_single_violin.py --violin 0 --n_jobs 16
    python run_single_violin.py --violin 3 --n_jobs 32 --max_order 15
"""

import argparse
import sys, os
import time
import numpy as np
from numpy import pi

# ── Arguments CLI ───────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--violin', type=int, required=True, help='Violin index (0-5)')
parser.add_argument('--n_jobs', type=int, default=-2, help='Number of joblib workers')
parser.add_argument('--max_order', type=int, default=15, help='Max SH order to test')
parser.add_argument('--project_dir', type=str, default=None,
                    help='Project root (parent of results/, libs/, scripts/)')
args = parser.parse_args()

V = args.violin
N_JOBS = args.n_jobs
MAX_ORDER = args.max_order

# ── Paths ───────────────────────────────────────────────────
# Autodetect project root: si lancé depuis notebooks/, scripts/, ou racine
if args.project_dir:
    PROJECT = os.path.abspath(args.project_dir)
else:
    # Essayer de remonter jusqu'à trouver results/
    cwd = os.path.abspath('.')
    for candidate in [cwd, os.path.join(cwd, '..'), os.path.join(cwd, '../..')]:
        if os.path.isdir(os.path.join(candidate, 'results')):
            PROJECT = os.path.abspath(candidate)
            break
    else:
        PROJECT = os.path.abspath('..')

RESULTS = os.path.join(PROJECT, 'results')
LIBS    = os.path.join(PROJECT, 'libs')
SCRIPTS = os.path.join(PROJECT, 'scripts')

for d in [LIBS, SCRIPTS]:
    if d not in sys.path:
        sys.path.insert(0, d)

print(f"[Violin {V}] Project root: {PROJECT}")
print(f"[Violin {V}] Results dir:  {RESULTS}")
print(f"[Violin {V}] n_jobs={N_JOBS}, max_order={MAX_ORDER}")

# ── Imports projet ──────────────────────────────────────────
from swd import spherical_processing as sp
from joblib import Parallel, delayed

# ── Paramètres physiques ────────────────────────────────────
Tc = 21.5
C = np.sqrt(1.4 * 287 * (Tc + 273))

frqmin = 100
frqMax = 12500

# ── Chargement des données ──────────────────────────────────
t0 = time.time()

NumViolon = np.load(os.path.join(RESULTS, 'NumViolon.npz'))['NumViolon']
XYZViolins = np.load(os.path.join(RESULTS, 'GeoCalib/XYZViolinsAligned.npy'))

NbMics = 256
NbSrcs = XYZViolins.shape[0] - NbMics
XYZHammerImpact = XYZViolins[NbSrcs - 1]
XYZ = XYZViolins - XYZHammerImpact
XYZm = XYZ[NbSrcs:]

data_frf = np.load(os.path.join(RESULTS, 'ViolinsFRFsAndRIs.npz'))
Pm_all = data_frf['Hhm']   # (NbViol, Nfreq_full, NbMics)
frq = data_frf['frq']
del data_frf

iBand = np.where((frq >= frqmin) & (frq <= frqMax))[0]
Band = frq[iBand]
Nfreqs = len(Band)
freqs = list(Band)

# Extraire uniquement le violon courant
Pmeas_v = Pm_all[V, iBand, :].T.copy()  # (NbMics, Nfreqs)
del Pm_all  # libérer la mémoire des 5 autres violons

print(f"[Violin {V}] Data loaded in {time.time()-t0:.1f}s. "
      f"Pmeas shape: {Pmeas_v.shape}, Nfreqs: {Nfreqs}")

# ── H_max et Kappa ──────────────────────────────────────────
# Charger si déjà calculé, sinon calculer
hmax_path = os.path.join(RESULTS, 'ViolinHmaxEtKappa.npz')

if os.path.exists(hmax_path):
    print(f"[Violin {V}] Loading pre-computed H_max and Kappa...")
    data = np.load(hmax_path)
    H_max = data['H_max']
    Kappa = data['KappaH_max']
    del data
else:
    print(f"[Violin {V}] Computing H_max (shared across violins)...")
    kvect = 2 * np.pi * np.array(Band) / C
    H_max = sp.compute_SphericalWavesbasis_origin_to_field(
        XYZm, kvect, MAX_ORDER, SH_center=np.array([0, 0, 0])
    )
    TrO_tmp = np.arange(MAX_ORDER + 1)

    def _cond_freq(H_freq, TrO_array):
        return [np.linalg.cond(H_freq[:, :(n+1)**2]) for n in TrO_array]

    results_k = Parallel(n_jobs=N_JOBS)(
        delayed(_cond_freq)(H_max[:, :, i], TrO_tmp)
        for i in range(Nfreqs)
    )
    Kappa = np.array(results_k).T
    np.savez(hmax_path, H_max=H_max, KappaH_max=Kappa, freqs=freqs, TrO=TrO_tmp)
    print(f"[Violin {V}] H_max saved.")

print(f"[Violin {V}] H_max shape: {H_max.shape}, Kappa shape: {Kappa.shape}")

# ── Transposition mémoire-optimale ──────────────────────────
# H_max: (NbMics, NbSH, Nfreqs) → H_t: (Nfreqs, NbMics, NbSH) C-contiguous
# + cast complex64 pour réduire empreinte mémoire et améliorer cache
print(f"[Violin {V}] Transposing H_max to freq-first layout + complex64...")
H_t = np.ascontiguousarray(H_max.transpose(2, 0, 1).astype(np.complex64))
Pmeas_c64 = np.ascontiguousarray(Pmeas_v.astype(np.complex64))
Kappa_f32 = Kappa.astype(np.float32)
del H_max, Pmeas_v  # libérer les originaux

# ── Sauvegarder en memmap pour partage joblib zero-copy ─────
from tempfile import mkdtemp
import shutil

tmpdir = mkdtemp(prefix=f'violin{V}_')
print(f"[Violin {V}] Temp dir: {tmpdir}")

def _save_mmap(arr, name):
    p = os.path.join(tmpdir, name)
    np.save(p, arr)
    return np.load(p, mmap_mode='r')

H_mm = _save_mmap(H_t, 'H_t.npy')
P_mm = _save_mmap(Pmeas_c64, 'P.npy')
K_mm = _save_mmap(Kappa_f32, 'K.npy')
del H_t, Pmeas_c64, Kappa_f32

# ── Paramètres d'optimisation ───────────────────────────────
TrO = np.arange(MAX_ORDER + 1)
LbdaList = np.logspace(-8, 0, 100)
lbda_arr = LbdaList.astype(np.float32)

Nv_sets = 5
rng = np.random.default_rng(42)  # seed fixe = reproductibilité
indices = rng.permutation(NbMics)
Vsets = [arr.tolist() for arr in np.array_split(indices, Nv_sets)]

# ── Worker optimisé: 1 SVD par (ordre, fold), sweep λ vectorisé ──
def optimize_freq(ifreq):
    """
    Pour une fréquence donnée:
    - Boucle sur les ordres de troncature
    - Pour chaque ordre et chaque fold CV: 1 seule SVD
    - Balayage des 100 lambdas par produit diagonal vectorisé
    
    Gain ~50× vs l'original (50 SVDs → 1 SVD par fold)
    """
    p_f = np.array(P_mm[:, ifreq], dtype=np.complex64)
    H_f = np.array(H_mm[ifreq], dtype=np.complex64)
    kap_f = K_mm[:, ifreq]

    NLbda = len(lbda_arr)
    Lcv = np.full((len(TrO), NLbda), np.nan, dtype=np.float32)
    Lsh = np.full((len(TrO), NLbda), np.nan, dtype=np.float32)

    norm_p = np.linalg.norm(p_f)
    if norm_p < 1e-30:
        return _make_result(ifreq, 0, 0, float(kap_f[0]), np.nan, np.full(len(TrO), np.nan), np.full(len(TrO), np.nan))

    for iTrO, NSHana in enumerate(TrO):
        nSH = (NSHana + 1) ** 2
        Hfull = H_f[:, :nSH]

        P_rec = np.zeros((NbMics, NLbda), dtype=np.complex64)

        try:
            U_sh, s_sh, Vh_sh = np.linalg.svd(Hfull, full_matrices=False)
            UhP_sh = U_sh.conj().T @ p_f
            s_f64_sh = s_sh.astype(np.float64)
            s2_sh = (s_f64_sh * s_f64_sh)[:, None]
            filt_sh = s_f64_sh[:, None] / (s2_sh + lbda_arr[None, :])
            Cmn_sh = Vh_sh.conj().T @ (filt_sh.astype(np.float32) * UhP_sh[:, None])
            P_rec_sh = Hfull @ Cmn_sh
            Lsh[iTrO, :] = np.linalg.norm(p_f[:, None] - P_rec_sh, axis=0) / norm_p
        except (np.linalg.LinAlgError, ValueError):
            pass

        try:
            for ival in Vsets:
                ival_a = np.asarray(ival)
                mask = np.ones(NbMics, dtype=bool)
                mask[ival_a] = False

                H_int = Hfull[mask]
                H_val = Hfull[ival_a]
                P_int = p_f[mask]

                # ── Unique SVD pour ce (ordre, fold) ──
                U, s, Vh = np.linalg.svd(H_int, full_matrices=False)
                UhP = U.conj().T @ P_int         # (K,)

                # ── Sweep lambda vectorisé (Absolute Tikhonov = JASA paper) ──
                s_f64 = s.astype(np.float64)
                s2 = (s_f64 * s_f64)[:, None]             # (K, 1)
                
                # JASA formulation uses explicit lambda without relative shifting 
                filt = s_f64[:, None] / (s2 + lbda_arr[None, :])  # (K, NLbda)
                
                filt = filt.astype(np.float32)
                Cmn = Vh.conj().T @ (filt * UhP[:, None])     # (nSH, NLbda)
                P_rec[ival_a] = H_val @ Cmn       # (|ival|, NLbda)

        except (np.linalg.LinAlgError, ValueError):
            continue

        err = p_f[:, None] - P_rec
        Lcv[iTrO, :] = np.linalg.norm(err, axis=0) / norm_p

    # ── Sélection optimale (JASA paper formulation) ──
    # The threshold epsilon is fixed to 0.03 for experiments
    threshold = 0.03
    Lmin = np.nanmin(Lcv)
    vi = np.where(Lcv <= Lmin + threshold)

    if len(vi[0]) > 0:
        # N_opt is the lowest order satisfying the optimal threshold
        oN = np.min(vi[0])
        # lambda_opt minimizes the CV error at that chosen minimum order
        oL = np.nanargmin(Lcv[oN, :])
    else:
        flat = np.nanargmin(Lcv)
        oN, oL = np.unravel_index(flat, Lcv.shape)

    Lcv_min = np.nanmin(Lcv, axis=1)
    Lsh_min = np.nanmin(Lsh, axis=1)
    Lcv_argmin = np.nanargmin(Lcv, axis=1)

    return _make_result(ifreq, TrO[oN], LbdaList[oL], float(kap_f[oN]),
                        float(Lcv[oN, oL]), Lcv_min, Lsh_min, Lcv_argmin)


def _make_result(ifreq, torder, lbda, kappa, l_opt, lcv_min, lsh_min, lcv_argmin):
    return (ifreq, torder, lbda, kappa, l_opt, lcv_min, lsh_min, lcv_argmin)


# ── EXÉCUTION: Optimisation ─────────────────────────────────
print(f"\n[Violin {V}] Starting optimization: {Nfreqs} freqs × "
      f"{len(TrO)} orders × {len(LbdaList)} lambdas × {Nv_sets} folds")
print(f"[Violin {V}] (with SVD factorization: effectively {Nfreqs} × "
      f"{len(TrO)} × {Nv_sets} SVDs + vectorized lambda sweep)")

t1 = time.time()

results = Parallel(n_jobs=N_JOBS, verbose=10)(
    delayed(optimize_freq)(ifreq) for ifreq in range(Nfreqs)
)

t_opt = time.time() - t1
print(f"\n[Violin {V}] Optimization done in {t_opt:.1f}s "
      f"({t_opt/60:.1f}min)")

# ── Dépaqueter les résultats ────────────────────────────────
Torders = np.zeros(Nfreqs, dtype=int)
Lambdas = np.zeros(Nfreqs)
Kappas  = np.zeros(Nfreqs)
L_opt   = np.zeros(Nfreqs)
Lcv_all = np.zeros((Nfreqs, len(TrO)))
Lsh_all = np.zeros((Nfreqs, len(TrO)))
Lcv_argmin_all = np.zeros((Nfreqs, len(TrO)), dtype=int)

for (ifreq, torder, lbda, kappa, l, lcv_min, lsh_min, lcv_argmin) in results:
    Torders[ifreq] = torder
    Lambdas[ifreq] = lbda
    Kappas[ifreq]  = kappa
    L_opt[ifreq]   = l
    Lcv_all[ifreq, :] = lcv_min
    Lsh_all[ifreq, :] = lsh_min
    Lcv_argmin_all[ifreq, :] = lcv_argmin

from scipy.signal import medfilt
# Apply a median filter with a 3 kernel to the truncation order
Torders = medfilt(Torders, kernel_size=3).astype(int)

# Update parameters based on the new constrained Torders
for ifreq in range(Nfreqs):
    oN = Torders[ifreq]
    Lambdas[ifreq] = LbdaList[Lcv_argmin_all[ifreq, oN]]
    Kappas[ifreq]  = K_mm[oN, ifreq]
    L_opt[ifreq]   = Lcv_all[ifreq, oN]

# ── Calcul des Cmn ──────────────────────────────────────────
print(f"[Violin {V}] Computing Cmn with optimal parameters...")

# Recharger H_max en complex128 pour la précision du résultat final
data_h = np.load(os.path.join(RESULTS, 'ViolinHmaxEtKappa.npz'))
H_max_full = data_h['H_max']
del data_h

data_frf = np.load(os.path.join(RESULTS, 'ViolinsFRFsAndRIs.npz'))
Pmeas_final = data_frf['Hhm'][V, iBand, :].T  # (NbMics, Nfreqs)
del data_frf

NbSH_max = (MAX_ORDER + 1) ** 2
Cmn = np.zeros((NbSH_max, Nfreqs), dtype=complex)

t2 = time.time()
c_coeffs = sp.compute_SHcoefs_VariableLbdas(
    pmeas=Pmeas_final,
    H=H_max_full,
    N_SH_vect=Torders,
    lambda_reg=Lambdas
)
# c_coeffs has shape ((max(Torders)+1)**2, Nfreqs), which might be < NbSH_max
n_sh_ret = c_coeffs.shape[0]
Cmn[:n_sh_ret, :] = c_coeffs
print(f"[Violin {V}] Cmn computed in {time.time()-t2:.1f}s. Shape: {Cmn.shape}")

# ── Sauvegarde ──────────────────────────────────────────────
outpath = os.path.join(RESULTS, f'violin_{V}_optim_{MAX_ORDER}.npz')
np.savez(outpath,
         violin_index=V,
         violin_name=NumViolon[V] if V < len(NumViolon) else f"Violin_{V}",
         orders=Torders,
         lambdas=Lambdas,
         kappas=Kappas,
         L_opt=L_opt,
         Cmn=Cmn,
         freqs=np.array(freqs),
         Lcv_all=Lcv_all,
         Lsh_all=Lsh_all)

print(f"[Violin {V}] Results saved to {outpath}")

# ── Cleanup ─────────────────────────────────────────────────
shutil.rmtree(tmpdir, ignore_errors=True)

total = time.time() - t0
print(f"\n[Violin {V}] === TOTAL: {total:.1f}s ({total/60:.1f}min) ===")
