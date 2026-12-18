#!/usr/bin/env python
# coding: utf-8

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap
_bootstrap.setup(os.path.splitext(os.path.basename(__file__))[0])

# In[1]:


get_ipython().run_line_magic('matplotlib', 'inline')
# Add the directory containing the package to sys.path
import sys, os
package_dir = os.path.abspath("../libs")
if package_dir not in sys.path:
    sys.path.insert(0, package_dir)

from swd import spherical_processing as sp
from swd import geotools as geo
from swd import plots as splots
import swd as swd
import importlib

importlib.reload(swd.plots)
import numpy as np
from numpy import pi, cos, sin
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")
from tqdm import tqdm
np.set_printoptions(precision=2, suppress=True)
# Enable LaTeX rendering
# Improve resolution
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# Import utils_DirViolins
scripts_dir = os.path.abspath("../scripts")
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)
import utils_DirViolins as utils
importlib.reload(utils)
import utils_SH_selection
importlib.reload(utils_SH_selection)
from scipy.spatial.transform import Rotation

from scipy.stats import special_ortho_group   # Haar-uniform random SO(3)
from scipy.linalg import svd as scipy_svd


# In[2]:


#Vitesse du son au moment de la mesure, dependant de la temperature:
Tc = 21.5 
C = np.sqrt( 1.4 * 287 *(Tc + 273) )
Path = './'
NbViol = 6
Dyn = 36

NumViolon = np.load('./../results/NumViolon.npz')['NumViolon']


# ## Load the Spherical Harmonics Spectra

# In[3]:


MAX_ORDER = 15
CmnFileName = f'./../results/CmnO{MAX_ORDER}_Optimization_Results.npz'
data = np.load(CmnFileName, allow_pickle=True)
results_orders = data['orders']
results_lambdas = data['lambdas']
results_freqs = data['freqs']
Cmn_all = data['Cmn_all']
print(f"Loaded detailed optimization results from {CmnFileName}")


# In[4]:


get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt

# Check if data is loaded
if 'Cmn_all' not in locals() or 'results_freqs' not in locals():
    print("Please run the data loading cell first.")
else:
    NbViol = Cmn_all.shape[0]
    NbSH_max = Cmn_all.shape[1]

    # Calculate Magnitude in dB
    epsilon = 1e-16
    Cmn_mag = np.abs(Cmn_all)
    Cmn_db = 20 * np.log10(Cmn_mag + epsilon)

    # Determine color scale (global)
    # Using a percentile or max for robustness
    # global_max = np.percentile(Cmn_db, 99.9) 
    global_max = np.max(Cmn_db)
    vmin = global_max - 60 # 60 dB dynamic range
    vmax = global_max

    # Calculate energy by order: E_n(ω) = Σ_{m=-n}^{n} |a_n^m|²
    MAX_ORDER_CALC = int(np.sqrt(NbSH_max)) - 1
    Cmn_energy_order = np.zeros((NbViol, MAX_ORDER_CALC + 1, Cmn_all.shape[2]))
    for order in range(MAX_ORDER_CALC + 1):
        start_idx = order**2
        end_idx = (order+1)**2
        Cmn_energy_order[:, order, :] = np.sum(np.abs(Cmn_all[:, start_idx:end_idx, :])**2, axis=1)

    Cmn_energy_order_db = 10 * np.log10(Cmn_energy_order + epsilon)
    global_max_energy = np.max(Cmn_energy_order_db)
    vmin_energy = global_max_energy - 60

    # Total radiated power: W(ω) = Σ_n E_n(ω), shape (NbViol, Nbf)
    W = np.sum(Cmn_energy_order, axis=1)
    # Mean power level per violin (dB re 1)
    W_mean_db = 10 * np.log10(np.mean(W, axis=1) + epsilon)

    fig, axes = plt.subplots(NbViol, 2, figsize=(10, 1.5 * NbViol), sharex=True, constrained_layout=True)
    if NbViol == 1: axes = np.array([axes])

    # Axes for pcolormesh
    # f_axis: (Nbf,)
    # sh_axis: (NbSH,)
    f_axis = results_freqs
    sh_axis = np.arange(NbSH_max)
    order_axis = np.arange(MAX_ORDER_CALC + 1)

    for v in range(NbViol):
        ax1 = axes[v, 0]
        ax2 = axes[v, 1]

        # Plot Heatmap (Coefficients)
        im1 = ax1.pcolormesh(f_axis, sh_axis, Cmn_db[v, :, :], 
                             vmin=vmin, vmax=vmax, cmap='inferno', shading='nearest')

        # Plot Heatmap (Energy by order)
        im2 = ax2.pcolormesh(f_axis, order_axis, Cmn_energy_order_db[v, :, :], 
                             vmin=vmin_energy, vmax=global_max_energy, cmap='inferno', shading='nearest')

        # Log scale for frequency
        ax1.set_xscale('log')
        ax2.set_xscale('log')

        # Labeling
        try:
            name = f"Violin {NumViolon[v]}"
        except:
            name = f"Violin {v}"

        # Add text label inside plot or title
        ax1.text(0.02, 0.9, name, transform=ax1.transAxes, color='white', fontweight='bold', ha='left', va='top', bbox=dict(facecolor='black', alpha=0.5))

        # Total radiated power label (mean over frequency)
        ax2.text(0.02, 0.97, f"$\\bar{{W}}$ = {W_mean_db[v]:.1f} dB",
                 transform=ax2.transAxes, color='white', fontsize=8, fontweight='bold',
                 ha='left', va='top', bbox=dict(facecolor='black', alpha=0.5))

        ax1.set_ylabel("SH Index $q$")
        ax2.set_ylabel("SH Order $L$")
        ax1.grid(axis='x', which='both', alpha=0.3)
        ax2.grid(axis='x', which='both', alpha=0.3)

        # Optional: Overlay Optimal Order curve?
        if 'results_orders' in locals():
            try:
                orders_dict = results_orders.item() if hasattr(results_orders, 'item') else results_orders
                if v in orders_dict:
                    ords = orders_dict[v]
                    q_curve = [(l+1)**2 for l in ords]
                    ax1.plot(f_axis, q_curve, 'w--', linewidth=1, alpha=0.7)
                    ax2.plot(f_axis, ords, 'w--', linewidth=1, alpha=0.7)
            except:
                pass

    axes[-1, 0].set_xlabel("Frequency (Hz)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")

    # Global Colorbars
    cbar1 = fig.colorbar(im1, ax=axes[:, 0], orientation='horizontal', label='SH Mag (dB)', pad=0.02, aspect=40)
    cbar2 = fig.colorbar(im2, ax=axes[:, 1], orientation='horizontal', label='Order Energy (dB)', pad=0.02, aspect=40)

    plt.suptitle(f"Spherical Harmonics Magnitude and Energy by Order (Max Order: {MAX_ORDER_CALC})", fontsize=14)
    plt.savefig('../results/Figures/SH_and_Order_Energy_Heatmaps.png', bbox_inches='tight', dpi=300)
    plt.show()


# In[7]:


get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
import numpy as np
import os

if 'Cmn_all' in locals() and 'results_freqs' in locals():
    NbViol = Cmn_all.shape[0]
    NbSH_max = Cmn_all.shape[1]
    MAX_ORDER_CALC = int(np.sqrt(NbSH_max)) - 1

    epsilon = 1e-16

    # E_n(ω): energy at SH order n, shape (NbViol, N+1, Nbf)
    Cmn_energy_order = np.zeros((NbViol, MAX_ORDER_CALC + 1, Cmn_all.shape[2]))
    for order in range(MAX_ORDER_CALC + 1):
        start_idx = order**2
        end_idx = (order + 1)**2
        Cmn_energy_order[:, order, :] = np.sum(np.abs(Cmn_all[:, start_idx:end_idx, :])**2, axis=1)

    # W(ω) = Σ_n E_n(ω), shape (NbViol, Nbf)
    W = np.sum(Cmn_energy_order, axis=1)

    # Ẽ_n = E_n / W  (normalised order energies), shape (NbViol, N+1, Nbf)
    E_tilde = Cmn_energy_order / (W[:, np.newaxis, :] + epsilon)

    # N_eff(ω) = exp(-Σ_n Ẽ_n ln Ẽ_n)  (exponentiated Shannon entropy)
    log_E = np.where(E_tilde > epsilon, np.log(E_tilde), 0.0)
    N_eff = np.exp(-np.sum(E_tilde * log_E, axis=1))   # shape (NbViol, Nbf)

    # --- 1/3-octave band averaging ---
    f_pos = results_freqs[results_freqs > 0]
    f_min, f_max = f_pos.min(), results_freqs.max()

    f_ref = 1000.0
    n_below = int(np.ceil(np.log2(f_ref / f_min) * 3))
    n_above = int(np.ceil(np.log2(f_max / f_ref) * 3))
    fc_all = f_ref * 2**(np.arange(-n_below, n_above + 1) / 3.0)
    fc = fc_all[(fc_all >= f_min * 2**(-1/6)) & (fc_all <= f_max * 2**(1/6))]

    f_lo = fc * 2**(-1/6)
    f_hi = fc * 2**(1/6)

    N_eff_band = np.full((NbViol, len(fc)), np.nan)
    for i, (fl, fh) in enumerate(zip(f_lo, f_hi)):
        m = (results_freqs >= fl) & (results_freqs < fh)
        if m.sum() > 0:
            N_eff_band[:, i] = np.mean(N_eff[:, m], axis=1)

    # Signature mode frequencies (Hz) — typical values, adjust as needed
    sig_modes = {'$A_0$': 270, '$B_1^-$': 466, '$B_1^+$': 530}

    # --- Plot ---
    fig, axes = plt.subplots(NbViol, 1, figsize=(9, 1.8 * NbViol),
                             sharex=True, sharey=True, constrained_layout=True)
    if NbViol == 1:
        axes = [axes]

    cmap = plt.get_cmap('tab10')

    for v in range(NbViol):
        ax = axes[v]
        valid = ~np.isnan(N_eff_band[v])
        ax.plot(fc[valid], N_eff_band[v][valid],
                color=cmap(v % 10), linewidth=1.5, marker='o', markersize=3)

        # Reference lines: single-order and full equipartition
        ax.axhline(1, color='gray', linestyle=':', linewidth=0.8, alpha=0.7, label='$N_{eff}=1$')
        ax.axhline(MAX_ORDER_CALC + 1, color='gray', linestyle='--', linewidth=0.8, alpha=0.7,
                   label=f'$N_{{eff}}={MAX_ORDER_CALC+1}$ (equip.)')

        # Signature mode vertical markers
        for label, freq in sig_modes.items():
            ax.axvline(freq, color='red', linestyle='--', linewidth=0.9, alpha=0.8)
            ax.text(freq, 0.96, label, color='red', fontsize=8,
                    ha='center', va='top', transform=ax.get_xaxis_transform())

        try:
            name = f"Violin {NumViolon[v]}"
        except:
            name = f"Violin {v}"

        ax.text(0.98, 0.95, name, transform=ax.transAxes, fontsize=9,
                fontweight='bold', ha='right', va='top')
        ax.set_ylabel("$N_{eff}$")
        ax.set_xscale('log')
        ax.set_ylim(bottom=0)
        ax.grid(True, which='both', alpha=0.3)

    axes[-1].set_xlabel("Frequency (Hz)")

    # Readable x-axis ticks at standard 1/3-octave centres
    std_ticks = [t for t in [100, 200, 500, 1000, 2000, 5000, 10000]
                 if f_min * 0.8 <= t <= f_max * 1.2]
    axes[-1].set_xticks(std_ticks)
    axes[-1].xaxis.set_major_formatter(plt.ScalarFormatter())

    axes[0].legend(loc='upper left', fontsize=8, framealpha=0.6)

    plt.suptitle(
        f"Effective Modal Order $N_{{eff}}(f)$ — 1/3-Octave Bands\n"
        f"($N_{{eff}}=1$: single-order radiation; "
        f"$N_{{eff}}={MAX_ORDER_CALC+1}$: full equipartition)",
        fontsize=11)

    os.makedirs('../results/Figures', exist_ok=True)
    plt.savefig('../results/Figures/Neff_ThirdOctave.png', bbox_inches='tight', dpi=300)
    plt.show()
else:
    print("Please run the data loading cell first.")

