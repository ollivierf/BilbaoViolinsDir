import sys, os
import numpy as np
from numpy import pi, cos, sin
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# Add project libraries
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
libs_dir = os.path.join(project_root, 'libs')
if libs_dir not in sys.path:
    sys.path.insert(0, libs_dir)
from swd import spherical_processing as sp
from swd import geotools as geo
from swd import plots as splots

# Add scripts
scripts_dir = os.path.join(project_root, 'scripts')
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)
try:
    import utils_DirViolins as utils
except ImportError:
    print("Warning: utils_DirViolins not found. Some features may be unavailable.")
try:
    import utils_SH_selection
except ImportError:
    print("Warning: utils_SH_selection not found. Some features may be unavailable.")

# --- Constants and data loading ---
Tc = 21.5
C = np.sqrt(1.4 * 287 * (Tc + 273))
MAX_ORDER = 15
NbViol = 6
results_dir = os.path.join(project_root, 'results')
CmnFileName = os.path.join(results_dir, f'CmnO{MAX_ORDER}_Optimization_Results.npz')
NumViolon = np.load(os.path.join(results_dir, 'NumViolon.npz'))['NumViolon']
data = np.load(CmnFileName, allow_pickle=True)
results_orders = data['orders']
results_lambdas = data['lambdas']
results_freqs = data['freqs']
Cmn_all = data['Cmn_all']
print(f"Loaded detailed optimization results from {CmnFileName}")

# --- Compute SH magnitude, order energy, and residual phase ---
NbSH_max = Cmn_all.shape[1]
epsilon = 1e-16
Cmn_mag = np.abs(Cmn_all)
Cmn_db = 20 * np.log10(Cmn_mag + epsilon)

# Global dB limits for all violins (match notebook)
global_max = np.max(Cmn_db)
vmin = global_max - 60
vmax = global_max

# Order energy
MAX_ORDER_CALC = int(np.sqrt(NbSH_max)) - 1
Cmn_energy_order = np.zeros((NbViol, MAX_ORDER_CALC + 1, Cmn_all.shape[2]))
for order in range(MAX_ORDER_CALC + 1):
    start_idx = order**2
    end_idx = (order+1)**2
    Cmn_energy_order[:, order, :] = np.sum(np.abs(Cmn_all[:, start_idx:end_idx, :])**2, axis=1)
Cmn_energy_order_db = 10 * np.log10(Cmn_energy_order + epsilon)
global_max_energy = np.max(Cmn_energy_order_db)
vmin_energy = global_max_energy - 60

# SH residual phase (unwrap phase minus mean linear trend per SH)
Cmn_phase = np.angle(Cmn_all)
Cmn_phase_unwrapped = np.unwrap(Cmn_phase, axis=-1)
Cmn_phase_residual = np.zeros_like(Cmn_phase_unwrapped)
for v in range(NbViol):
    for q in range(NbSH_max):
        # Fit and remove linear trend (residual phase)
        x = np.arange(Cmn_phase_unwrapped.shape[2])
        y = Cmn_phase_unwrapped[v, q, :]
        p = np.polyfit(x, y, 1)
        trend = np.polyval(p, x)
        Cmn_phase_residual[v, q, :] = y - trend

# --- Plot vertically for each violin ---
figures_dir = os.path.join(results_dir, 'Figures')
os.makedirs(figures_dir, exist_ok=True)
for v in range(NbViol):
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    f_axis = results_freqs
    sh_axis = np.arange(NbSH_max)
    order_axis = np.arange(MAX_ORDER_CALC + 1)

    # SH magnitude heatmap
    im1 = axs[0].pcolormesh(f_axis, sh_axis, Cmn_db[v, :, :], 
                            vmin=vmin, vmax=vmax, cmap='inferno', shading='nearest')
    axs[0].set_ylabel("SH Index $q$")
    axs[0].set_title(f"Violin {NumViolon[v]} - SH Magnitude (dB)")
    axs[0].set_xscale('log')
    axs[0].grid(axis='x', which='both', alpha=0.3)


    # Center colormap and set alpha by normalized magnitude
    phase_data = Cmn_phase_residual[v, :, :]
    mag_data = Cmn_db[v, :, :]
    # Normalize magnitude to [0, 1] for alpha
    mag_norm = (mag_data - vmin) / (vmax - vmin)
    mag_norm = np.clip(mag_norm, 0, 1)
    # Center phase colormap
    absmax = np.max(np.abs(phase_data))
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=-absmax, vmax=absmax)
    # pcolormesh expects RGBA for alpha blending
    cmap = plt.get_cmap('seismic')
    rgba = cmap(norm(phase_data))
    rgba[..., -1] = mag_norm  # set alpha channel
    im2 = axs[1].imshow(rgba, aspect='auto', origin='lower',
                       extent=[f_axis[0], f_axis[-1], sh_axis[0], sh_axis[-1]],
                       interpolation='nearest')
    axs[1].set_ylabel("SH Index $q$")
    axs[1].set_title("SH Residual Phase (rad, detrended)")
    axs[1].set_xscale('log')
    axs[1].grid(axis='x', which='both', alpha=0.3)

    # Order energy heatmap
    im3 = axs[2].pcolormesh(f_axis, order_axis, Cmn_energy_order_db[v, :, :], 
                            vmin=vmin_energy, vmax=global_max_energy, cmap='inferno', shading='nearest')
    axs[2].set_ylabel("SH Order $L$")
    axs[2].set_xlabel("Frequency (Hz)")
    axs[2].set_title("Order Energy (dB)")
    axs[2].set_xscale('log')
    axs[2].grid(axis='x', which='both', alpha=0.3)


    # Vertical colorbars
    cbar1 = fig.colorbar(im1, ax=axs[0], orientation='vertical', label='SH Mag (dB)', pad=0.01, aspect=30)
    # For the residual phase, create a ScalarMappable for the colorbar
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    absmax = np.max(np.abs(Cmn_phase_residual[v, :, :]))
    norm = Normalize(vmin=-absmax, vmax=absmax)
    sm = ScalarMappable(norm=norm, cmap='seismic')
    sm.set_array([])
    cbar2 = fig.colorbar(sm, ax=axs[1], orientation='vertical', label='SH Residual Phase (rad)', pad=0.01, aspect=30)
    cbar3 = fig.colorbar(im3, ax=axs[2], orientation='vertical', label='Order Energy (dB)', pad=0.01, aspect=30)

    outpath = os.path.join(figures_dir, f'SH_and_Order_Energy_Vertical_violin_{v}_{NumViolon[v]}.png')
    plt.savefig(outpath, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved {outpath}")
