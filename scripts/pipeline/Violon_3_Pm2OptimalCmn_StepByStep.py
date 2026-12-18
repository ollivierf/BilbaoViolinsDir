#!/usr/bin/env python
# coding: utf-8

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap
_bootstrap.setup(os.path.splitext(os.path.basename(__file__))[0])

# # Optimal Spherical Harmonic Coefficients (Step-by-Step)
# **Conversion of `run_single_violin_jasa.py` to an interactive Jupyter Notebook.**
# 
# This notebook processes a single violin, optimizes the truncation order and regularization ($\lambda$), and calculates the optimal Spherical Harmonics (SH) coefficients $C_{mn}$.
# 
# ## 1. Import Libraries & Setup Paths
# 
# We start by importing the necessary libraries for signal processing, spherical harmonic computation, and parallel computing. We also establish our project structure context.

# In[ ]:


import os, sys, time
import numpy as np
from joblib import Parallel, delayed

from tempfile import mkdtemp
import shutil

# Override CLI arguments for Notebook execution
V = 0           # Violin index (0-5)
N_JOBS = 16     # Number of joblib workers (-1 for all cores, >0 for specific amounts)
MAX_ORDER = 15  # Max SH order to test

# Project roots and directories
cwd = os.path.abspath('.')
PROJECT = os.path.abspath(os.path.join(cwd, '..'))

RESULTS = os.path.join(PROJECT, 'results')
LIBS    = os.path.join(PROJECT, 'libs')
SCRIPTS = os.path.join(PROJECT, 'scripts')

for d in [LIBS, SCRIPTS]:
    if d not in sys.path:
        sys.path.insert(0, d)

from swd import spherical_processing as sp

print(f"[Violin {V}] Project root: {PROJECT}")
print(f"[Violin {V}] Results dir:  {RESULTS}")
print(f"[Violin {V}] n_jobs={N_JOBS}, max_order={MAX_ORDER}")


# ## 2. Load Target Data
# We load the pre-computed complex Frequency Response Functions (FRFs) gathered from the violins arrays. The measurements $P_{meas}(f)$ provide the spherical radiation data up to 12.5 kHz which must be fitted to spherical harmonic basis functions (up to `MAX_ORDER`).

# In[ ]:


Tc = 21.5  # Temperature (Celsius)
C = np.sqrt(1.4 * 287 * (Tc + 273))  # Speed of Sound (m/s)

frqmin, frqMax = 100, 12500

t0 = time.time()

# Microphone and source positions (Origin = Hammer impact)
NumViolon = np.load(os.path.join(RESULTS, 'NumViolon.npz'))['NumViolon']
XYZViolins = np.load(os.path.join(RESULTS, 'XYZViolinsAligned.npy'))

NbMics = 256
NbSrcs = XYZViolins.shape[0] - NbMics
XYZHammerImpact = XYZViolins[NbSrcs - 1]
XYZ = XYZViolins - XYZHammerImpact
XYZm = XYZ[NbSrcs:]

# Complex pressures measured by microphone array for all violins
data_frf = np.load(os.path.join(RESULTS, 'ViolinsFRFsAndRIs.npz'))
Pm_all = data_frf['Hhm']   # Shape: (NbViol, Nfreq_full, NbMics)
frq = data_frf['frq']
del data_frf

iBand = np.where((frq >= frqmin) & (frq <= frqMax))[0]
Band = frq[iBand]
Nfreqs = len(Band)
freqs = list(Band)

# We extract ONLY the requested violin currently processed
Pmeas_v = Pm_all[V, iBand, :].T.copy()  # Shape transposed: (NbMics, Nfreqs)
del Pm_all

print(f"[Violin {V}] Data loaded in {time.time()-t0:.1f}s. "
      f"Pmeas shape: {Pmeas_v.shape}, Nfreqs: {Nfreqs}")


# ## 3. Define Spherical Harmonic Basis (`H_max` and `Kappa`)
# We must define or load the real spherical harmonic radiation evaluation matrix (`H_max`). Building this structure across the microphone grid up to $l_{max}=15$ requires evaluating special functions over angular directions per measurement point. Pre-compiled $H_{max}$ is cached if previously requested.

# In[ ]:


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

    results_k = Parallel(n_jobs=1)( # Limit jobs locally unless running on cluser
        delayed(_cond_freq)(H_max[:, :, i], TrO_tmp)
        for i in range(Nfreqs)
    )
    Kappa = np.array(results_k).T
    np.savez(hmax_path, H_max=H_max, KappaH_max=Kappa, freqs=freqs, TrO=TrO_tmp)
    print(f"[Violin {V}] H_max saved.")

print(f"[Violin {V}] H_max shape: {H_max.shape}, Kappa shape: {Kappa.shape}")

# Prepping inputs optimally in Memory Map structure to prevent excessive duplication across jobs
print(f"[Violin {V}] Transposing H_max to freq-first layout + complex64 for optimization...")
H_t = np.ascontiguousarray(H_max.transpose(2, 0, 1).astype(np.complex64))
Pmeas_c64 = np.ascontiguousarray(Pmeas_v.astype(np.complex64))
Kappa_f32 = Kappa.astype(np.float32)

del H_max, Pmeas_v  # libérer les originaux

tmpdir = mkdtemp(prefix=f'violin{V}_')
print(f"[Violin {V}] Temp dir mapped at: {tmpdir}")

def _save_mmap(arr, name):
    p = os.path.join(tmpdir, name)
    np.save(p, arr)
    return np.load(p, mmap_mode='r')

H_mm = _save_mmap(H_t, 'H_t.npy')
P_mm = _save_mmap(Pmeas_c64, 'P.npy')
K_mm = _save_mmap(Kappa_f32, 'K.npy')
del H_t, Pmeas_c64, Kappa_f32


# ## 4. Define Objective Function
# The fitting optimization objective relies on measuring residuals $||P_{meas} - H \cdot C_{mn}||_2$. Since the matrices are potentially poorly conditioned, Tikhonov regularization is added. A K-fold nested Cross Validation routine evaluates performance for varying SH truncations levels (`TrO`) spanning up to `MAX_ORDER` and lambda Tikhonov values.

# ### Mathematical Process: SVD, Tikhonov Regularization, and Optimal Parameters
# 
# The forward mathematical model formulates the sound pressure field $P$ at the microphone positions identically as a sum of spherical waves:
# $$ P_{meas} = H \cdot C_{mn} $$
# where $H \in \mathbb{C}^{M \times N_{sh}}$ defines the spherical transfer matrix linking the source origin to the $M$ microphones up to $N_{sh} = (L+1)^2$ terms (where $L$ is the truncation order). 
# 
# Because the matrix $H$ is often severely ill-conditioned (especially for low frequencies and high orders), directly inverting it causes error amplification. We stabilize the inverse problem using **Singular Value Decomposition (SVD)**:
# $$ H = U \Sigma V^H $$
# 
# And apply **Tikhonov Regularization** ($\lambda$) to filter out singularity limits during the pseudo-inverse reconstruction:
# $$ C_{mn} = V (\Sigma^2 + \lambda I)^{-1} \Sigma U^H P_{meas} $$
# where $\Sigma$ contains the singular values $s_i$. 
# 
# Two complementary error metrics are tracked over the full $(L, \lambda)$ grid:
# 
# **1. In-sample SH reconstruction error $L_{sh}$** — computed using *all* $M$ microphones:
# $$ L_{sh} = 10 \cdot \log_{10} \left( \frac{||P_{meas} - H \cdot C_{mn}^{full}||_2^2}{||P_{meas}||_2^2} \right) $$
# This measures how well the fitted coefficients reproduce the training data itself. It monotonically decreases with increasing $L$ or decreasing $\lambda$, so it cannot alone detect over-fitting.
# 
# **2. Cross-validation error $L_{cv}$** — computed by $K$-fold hold-out:
# 1. **Split dataset**: Divide $M$ microphones into a fixed training subset and a validation subset.
# 2. **Train**: Compute $C_{mn}^{train}$ using the training subset only.
# 3. **Predict**: Project responses backward onto the validation array subsets: $P_{rec}^{val} = H_{val} \cdot C_{mn}^{train}$.
# 4. **Evaluate Error**: $\epsilon_{cv} = 10 \cdot \log_{10} \left( \frac{||P_{meas} - P_{rec}||_2^2}{||P_{meas}||_2^2} \right)$.
# 
# To select the unconditionally **optimal $(L, \lambda)$**, the minimum of $L_{cv}$ (not $L_{sh}$) is used, applying a soft $0.1\,\text{dB}$ threshold to favor the smallest order and highest regularization within the near-optimal region. The corresponding $L_{sh}$ value at the selected $(L, \lambda)$ is stored as `best_Lsh`, providing a diagnostic of in-sample fit quality at the CV-optimal operating point.

# In[ ]:


# --- Optimization Parameters Setup ---

TrO = np.arange(MAX_ORDER + 1)
LbdaList = np.logspace(-8, 0, 100) # Grid of regularization Lambdas to sweep over
lbda_arr = LbdaList.astype(np.float32)

Nv_sets = 5
rng = np.random.default_rng(42)  # RNG with fixed seed for dataset slicing consistency
indices = rng.permutation(NbMics)
Vsets = [arr.tolist() for arr in np.array_split(indices, Nv_sets)]

def _make_result(ifreq, best_TrO, best_Lbda, best_K, best_Lsh, Lcv, Lsh):
    return {
        'ifreq': ifreq,
        'TrO': best_TrO,
        'Lbda': best_Lbda,
        'K': best_K,
        'Lsh': best_Lsh,
        'Lcv_map': Lcv,
        'Lsh_map': Lsh
    }

# ── Worker Method: 1 SVD by (Order, CV Fold) ──
def optimize_freq(ifreq):
    """
    Computes inverse projections globally for a specific frequency `ifreq`. 
    Runs SVDs on subsets and calculates coefficients for validation points predicting errors across all possible truncations and lambda sweeps securely avoiding data-overlap bias.
    """

    # Load mapping blocks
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
            # Reconstruct the global SH coefficients estimation for testing error threshold limits
            U_sh, s_sh, Vh_sh = np.linalg.svd(Hfull, full_matrices=False)
            UhP_sh = U_sh.conj().T @ p_f
            s_f64_sh = s_sh.astype(np.float64)
            s2_sh = (s_f64_sh * s_f64_sh)[:, None]
            filt_sh = s_f64_sh[:, None] / (s2_sh + lbda_arr[None, :])
            Cmn_sh = Vh_sh.conj().T @ (filt_sh.astype(np.float32) * UhP_sh[:, None])

            P_rec_sh = Hfull @ Cmn_sh
            err_sh = p_f[:, None] - P_rec_sh
            Lsh[iTrO, :] = 10 * np.log10(np.sum(np.abs(err_sh)**2, axis=0) / (norm_p**2))
        except np.linalg.LinAlgError:
            pass

        # N-fold CV for real unbiased error verification
        for idx_fold, val_idx in enumerate(Vsets):
            train_idx = np.setdiff1d(np.arange(NbMics), val_idx)
            H_train = Hfull[train_idx]
            p_train = p_f[train_idx]
            H_val = Hfull[val_idx]

            try:
                U, s, Vh = np.linalg.svd(H_train, full_matrices=False)
                UhP = U.conj().T @ p_train
                s_f64 = s.astype(np.float64)
                s2 = (s_f64 * s_f64)[:, None]
                filt = s_f64[:, None] / (s2 + lbda_arr[None, :])
                CmnVal = Vh.conj().T @ (filt.astype(np.float32) * UhP[:, None])
                P_rec[val_idx, :] = H_val @ CmnVal
            except np.linalg.LinAlgError:
                pass

        # Compute log squared prediction error per degree of regularization constraint
        err_cv = p_f[:, None] - P_rec
        Lcv[iTrO, :] = 10 * np.log10(np.sum(np.abs(err_cv)**2, axis=0) / (norm_p**2))

    if np.all(np.isnan(Lcv)):
        return _make_result(ifreq, 0, 0, float(kap_f[0]), np.nan, Lcv, Lsh)

    # Resolve arg min of error prediction threshold
    mincv = np.nanmin(Lcv)
    idx_min = np.where(Lcv <= mincv + 0.1) # Soft threshold inside the 0.1dB range

    if len(idx_min[0]) > 0:
        valid_orders = idx_min[0]
        min_order = np.min(valid_orders)

        best_TrO = TrO[min_order]
        best_K = float(kap_f[min_order])

        lambdas_for_min_order = idx_min[1][valid_orders == min_order]
        best_Lbda = float(lbda_arr[np.max(lambdas_for_min_order)])  # Use maximum regularization (most stable) yielding optimal accuracy constraint

        best_Lsh = Lsh[min_order, np.max(lambdas_for_min_order)]
    else:
        best_TrO, best_Lbda, best_K, best_Lsh = 0, 0.0, float(kap_f[0]), np.nan

    return _make_result(ifreq, best_TrO, best_Lbda, best_K, best_Lsh, Lcv, Lsh)


# ## 5. Optimize SH Coefficients
# Using Joblib, we parallelize this optimization mapping logic over all frequencies inside the selected frequency band simultaneously. This maps the minimal reconstruction errors $||P_{rec} - P_{meas}||_2^2$ towards resolving the true global analytical projection of the optimal signal Spherical Coefficients $C_{mn}$.

# In[ ]:


print(f"[Violin {V}] Starting optimization loop ({Nfreqs} freqs)...")
t1 = time.time()

# --- Run Parallel Execution ---
results = Parallel(n_jobs=1)( # Limit jobs locally unless running on cluser
    delayed(optimize_freq)(i) for i in range(Nfreqs)
)

print(f"[Violin {V}] Optimization done in {time.time()-t1:.1f}s.")

# --- Unpack Optimization Results ---
res_TrO  = np.zeros(Nfreqs, dtype=int)
res_Lbda = np.zeros(Nfreqs, dtype=np.float32)
res_K    = np.zeros(Nfreqs, dtype=np.float32)

Lcv_all = np.zeros((Nfreqs, len(TrO), len(lbda_arr)), dtype=np.float32)
Lsh_all = np.zeros((Nfreqs, len(TrO), len(lbda_arr)), dtype=np.float32)

for i, r in enumerate(results):
    if r['TrO'] > 0:  
        idx = r['ifreq']
        res_TrO[idx]  = r['TrO']
        res_Lbda[idx] = r['Lbda']
        res_K[idx]    = r['K']
        Lcv_all[idx]  = r['Lcv_map']
        Lsh_all[idx]  = r['Lsh_map']

print(f"Sample resulting Order configuration: {res_TrO[::100][:5]}")
print(f"Sample resulting Lambda regularizers configuration: {res_Lbda[::100][:5]}")


# ## 6. Evaluate Optimal Reconstruction
# Finally we construct the continuous Spherical Harmonic spatial grid components for saving: using the regularized Tikhonov pseudo-inverse on `H_max` computed specifically with the uniquely optimal configuration $C_{mn}$. The overall data structure bounds the SH parameters $C_{mn}$, lambda filters, validation error threshold limits `Lcv_all` and the actual evaluation limits `Lsh_all`. We finish the script outputting the final saved arrays to memory.

# In[ ]:


# Final Output Mapping
def _solve_optimal(i):
    """ Builds actual Cmn using the best parameters """
    opt_TrO = res_TrO[i]
    opt_Lbda = res_Lbda[i]

    nSH = (opt_TrO + 1) ** 2
    Hfull = np.array(H_mm[i, :, :nSH], dtype=np.complex64)
    p_f = np.array(P_mm[:, i], dtype=np.complex64)

    try:
        U, s, Vh = np.linalg.svd(Hfull, full_matrices=False)
        UhP = U.conj().T @ p_f
        s2 = s * s
        filt = s / (s2 + opt_Lbda)
        cmn = Vh.conj().T @ (filt * UhP)
        return i, nSH, cmn
    except np.linalg.LinAlgError:
        return i, nSH, np.zeros(nSH, dtype=np.complex64)

print(f"[Violin {V}] Computing optimal Cmn...")
Cmn_opt = np.zeros((Nfreqs, (MAX_ORDER+1)**2), dtype=np.complex64)

# --- Final solve (fast enough, 1 thread or n_jobs depending on setup) ---
results_opt = Parallel(n_jobs=1)(
    delayed(_solve_optimal)(i) for i in range(Nfreqs) if res_TrO[i] > 0
)

for r in results_opt:
    i, nSH, c_val = r
    Cmn_opt[i, :nSH] = c_val

out_dict = {
    'TrO': res_TrO,
    'Lbda': res_Lbda,
    'Kappa': res_K,
    'Cmn': Cmn_opt,
    'Lcv': Lcv_all,
    'Lsh': Lsh_all,
    'freqs': freqs
}

print(f"[Violin {V}] Cleaning temp memmap dir: {tmpdir}")
shutil.rmtree(tmpdir, ignore_errors=True)

save_path = os.path.join(RESULTS, f'violin_{V}_optim_{MAX_ORDER}_Notebook.npz')
np.savez_compressed(save_path, **out_dict)
print(f"[Violin {V}] Saved {save_path}. Execution entirely complete in {time.time()-t0:.1f}s.")

