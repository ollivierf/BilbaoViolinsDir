#!/usr/bin/env python
# coding: utf-8

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap
_bootstrap.setup(os.path.splitext(os.path.basename(__file__))[0])

# In[1]:


get_ipython().run_line_magic('matplotlib', 'widget')
# Add the directory containing the package to sys.path
import sys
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


# In[2]:


#Vitesse du son au moment de la mesure, dependant de la temperature:
Tc = 21.5 
C = np.sqrt( 1.4 * 287 *(Tc + 273) )
Path = './'
NbMems = 256
NbViolTot = 6
NbViol = 6
NumViolon = [1, 4, 5, 9, 11, 13]  # Violons a analyser
DyndB = 90

NumViolon = np.load('./../results/NumViolon.npz')['NumViolon']
XYZViolins = np.load('./../results/GeoCalib/XYZViolinsAligned.npy')

NbMics = 256
NbSrcs = XYZViolins.shape[0] - NbMics

XYZHammerImpact = XYZViolins[NbSrcs-1]
XYZ = XYZViolins-XYZHammerImpact
XYZs = XYZ[:NbSrcs-1]
XYZm = XYZ[NbSrcs:]
XYZHammerImpact = XYZ[NbSrcs-1]


# In[3]:


import sys
if '../scripts' not in sys.path:
    sys.path.insert(0, '../scripts')

import utils_DirViolins as udv
import importlib
importlib.reload(udv)
from matplotlib.colors import LinearSegmentedColormap

vertices, faces = udv.load_violin_mesh('../src/Meshes/Violin.ply')

# Plot array using threejs interactively
_= udv.plot_array_matplotlib(XYZm, None, XYZHammerImpact, vertices, faces, NbMics,
                           mic_s=50, mic_c=XYZm[:, 0], mic_cmap='plasma')
#_ = udv.plot_array_threejs(XYZm, None, XYZHammerImpact, vertices, faces, NbMics)


# In[4]:


import os
import sys

# In this repo layout, swd modules live under libs
swd_root_dir = os.path.abspath(os.path.join('..', 'libs'))
if swd_root_dir not in sys.path:
    sys.path.insert(0, swd_root_dir)

import swd.spherical_processing as swd
import swd.geotools as geom

Max_Order = 15
CmnFileName = f'./../results/CmnO{Max_Order}_Optimization_Results.npz'
Cmn = np.load(CmnFileName)['Cmn_all']
frq = np.load(CmnFileName)['freqs']
kvect = 2*np.pi*frq/C
NbFreqs = len(kvect)
frqMax = frq[-1]
N_SH = int(np.sqrt(Cmn.shape[1]) - 1)
f_FFD_max = kvect[N_SH] * C / (2 * np.pi)


# In[5]:


# Compute 3D FFD (Far-Field Directivity Dinf) from SH coefficients

Dirs, weights = geom.create_equal_angle_grid(N = 15)
NbDirs = Dirs.shape[0]
print(f"Starting far-field directivity (Dinf) computation...")

FFD = np.zeros((NbViol, NbDirs, NbFreqs), dtype=np.complex128)
print(f"FFD shape: {FFD.shape}, dtype: {FFD.dtype}")
for i in tqdm(range(NbViol), desc="Violins"):    
    FFD[i] = swd.compute_Dinf_from_SH_coefs_at_origin(Cmn[i], Dirs, kvect)

print("FFD computation complete!")
print(f"FFD magnitude range: [{np.abs(FFD).min():.3e}, {np.abs(FFD).max():.3e}]")
print(f"FFD real part range: [{FFD.real.min():.3e}, {FFD.real.max():.3e}]")
print(f"FFD imag part range: [{FFD.imag.min():.3e}, {FFD.imag.max():.3e}]")


# ## Physical interpretation of the common residual delay $\Delta r$
# 
# The excess phase is computed by removing the free-field propagation delay $2\pi f R / C$ from the unwrapped phase. After further subtracting the direction-averaged linear trend (fit vs. frequency), a nearly constant additional delay $\Delta r / C$ remains, common to all violins.
# 
# **Most probable causes:**
# 
# 1. **Effective acoustic center offset**: The violin radiates from its entire body, not from the origin (bridge/impact point). The linear phase slope corresponds to the centroid of radiation being displaced from the reference point by $\Delta r$ on average. This is the "acoustic center" of the instrument — a geometric/radiation property shared by all instruments of similar shape.
# 
# 2. **Minimum-phase decomposition**: The total transfer function = minimum-phase part × all-pass part. The linear phase trend is the all-pass (pure delay) component. It encodes the *non-minimum-phase* nature of the radiation: even after removing free-field propagation to $R$, the instrument introduces a residual group delay $\tau = \Delta r / C$ common to all directions and all violins.
# 
# 3. **Structural propagation delay**: Vibration injected at the bridge travels through the plate before being radiated. The finite plate wave speed adds a small but systematic delay before acoustic radiation begins, roughly instrument-size-dependent — hence similar across violins of standard dimensions.
# 
# 4. **Measurement alignment**: If the coordinate origin used in the SH reconstruction does not exactly coincide with the true acoustic center of the instrument, the residual delay absorbs that offset.
# 
# **In summary**: $\Delta r$ most likely reflects the **displacement between the mechanical excitation reference (bridge) and the effective acoustic radiation center** of the violin body — a structural property common to all instruments of standard size, not a time-of-flight artifact.

# In[6]:


# Sagittal slice: Back(-90) -> Top(0) -> Front(90) -> Bottom(180) -> Back(270)

# Subsample FFD to avoid MemoryError during percentile calculation
if 'FFD' in locals():
    GlobMax = np.percentile(np.abs(FFD[:, ::5, ::5]), 99.9)
    print(f"Global max of |FFD| (99.9%): {GlobMax:.4e}")
    del FFD # Free up ~100 MiB of RAM immediately since FFD isn't needed anymore

import gc
gc.collect() # Force garbage collection before allocating new arrays

Th_plot = np.linspace(-np.pi/2, 3*np.pi/2, 361) # 1-degree resolution continuous axis
Th_eval = np.zeros_like(Th_plot)
Phi_eval = np.zeros_like(Th_plot)

# Map continuous elevation to standard spherical coordinates: Theta in [0, pi], Phi in [0, 2pi)
for i, t in enumerate(Th_plot):
    if t < 0:
        Th_eval[i] = -t
        Phi_eval[i] = np.pi
    elif t <= np.pi:
        Th_eval[i] = t
        Phi_eval[i] = 0
    else:
        Th_eval[i] = 2*np.pi - t
        Phi_eval[i] = np.pi

Dirs_sag = np.column_stack((Th_eval, Phi_eval))
NbDirs = Dirs_sag.shape[0]
print(f"Starting Sagittal slice directivity (Dinf) computation...")

SagFFD = np.zeros((NbViol, NbDirs, NbFreqs), dtype=np.complex128)
print(f"SagFFD shape: {SagFFD.shape}, dtype: {SagFFD.dtype}")
for i in tqdm(range(NbViol), desc="Violins"):    
    SagFFD[i] = swd.compute_Dinf_from_SH_coefs_at_origin(Cmn[i], Dirs_sag, kvect)

print("Sagittal slice FFD computation complete!")
print(f"SagFFD magnitude range: [{np.abs(SagFFD).min():.3e}, {np.abs(SagFFD).max():.3e}]")
SagFFDdB = 20*np.log10(np.abs(SagFFD)/GlobMax)
SagFFDdB[SagFFDdB > 0] = 0


# Plotting
plt.close('all') # Clear past figures from ipympl memory
gc.collect() # Free up overhead memory

# Downsample mesh for plotting to prevent MemoryErrors (QuadMesh elements scale exponentially)
ds_th = 4
ds_f = 10
Th_plot_ds = Th_plot[::ds_th]
frq_ds = frq[::ds_f]

fs = 6
fig, axes = plt.subplots(5, NbViol, figsize=(NbViol*2, 8), sharex=True, sharey=True, constrained_layout=True)
fig.suptitle('Sagittal slice', fontsize=fs+2)

pcm_mag_list = []
pcm_raw_list = []
pcm_unwrapped_list = []
pcm_resphase_list = []
pcm_wrapres_list = []

for v in range(NbViol):
    # Downsampled data mapping for current violin
    slice_MdB = SagFFDdB[v, ::ds_th, ::ds_f]
    slice_Ang = np.angle(SagFFD[v, ::ds_th, ::ds_f])

    # --- Magnitude Plot (Row 0) ---
    ax_mag = axes[0, v]
    pcm_mag = ax_mag.pcolormesh(frq_ds, Th_plot_ds * 180 / np.pi, slice_MdB, cmap='inferno', vmin=-DyndB, vmax=0, shading='auto', rasterized=True)
    pcm_mag_list.append(pcm_mag)
    ax_mag.set_title(f'V{NumViolon[v]} |D| (dB)', fontsize=fs)
    ax_mag.tick_params(labelsize=fs)
    ax_mag.set_xscale('log')
    ax_mag.set_xlim(100, frqMax)
    if v == 0:
        ax_mag.set_ylabel('Elevation (deg)', fontsize=fs)

    alpha = np.clip((slice_MdB - (-DyndB)) / DyndB, 0, 1).flatten()

    # --- Raw Phase Plot (Row 1) ---
    ax_raw = axes[1, v]
    pcm_raw = ax_raw.pcolormesh(frq_ds, Th_plot_ds * 180 / np.pi, slice_Ang, cmap='hsv', vmin=-np.pi, vmax=np.pi, shading='auto', rasterized=True)
    pcm_raw_list.append(pcm_raw)
    norm_raw = plt.Normalize(-np.pi, np.pi)
    raw_colors = plt.get_cmap('hsv')(norm_raw(slice_Ang)).reshape(-1, 4)
    raw_colors[:, 3] = alpha
    pcm_raw.set_array(None)
    pcm_raw.set_facecolors(raw_colors)
    ax_raw.set_title(f'V{NumViolon[v]} Raw Phase', fontsize=fs)
    ax_raw.tick_params(labelsize=fs)
    ax_raw.set_xscale('log')
    ax_raw.set_xlim(100, frqMax)
    if v == 0:
        ax_raw.set_ylabel('Elevation (deg)', fontsize=fs)

    # --- Unwrapped Phase Plot (Row 2) ---
    UnwrappedPhase = np.unwrap(slice_Ang, axis=1)

    mean_up = np.mean(UnwrappedPhase, axis=0)
    fit_mask = (frq_ds >= 500) & (frq_ds <= 5000)
    slope, intercept = np.polyfit(frq_ds[fit_mask], mean_up[fit_mask], 1)
    common_delay_ms = (slope / (2 * np.pi)) * 1000

    UnwrappedPhase -= np.round(intercept / (2 * np.pi)) * 2 * np.pi

    ep_lim = np.percentile(np.abs(UnwrappedPhase), 98)
    ax_uw = axes[2, v]
    pcm_uw = ax_uw.pcolormesh(frq_ds, Th_plot_ds * 180 / np.pi, UnwrappedPhase, cmap='seismic', vmin=-ep_lim, vmax=ep_lim, shading='auto', rasterized=True)
    pcm_unwrapped_list.append(pcm_uw)
    norm_uw = plt.Normalize(-ep_lim, ep_lim)
    uw_colors = plt.get_cmap('seismic')(norm_uw(UnwrappedPhase)).reshape(-1, 4)
    uw_colors[:, 3] = alpha
    pcm_uw.set_array(None)
    pcm_uw.set_facecolors(uw_colors)
    ax_uw.set_title(f'V{NumViolon[v]} Unw. Phase', fontsize=fs)
    ax_uw.tick_params(labelsize=fs)
    ax_uw.set_xscale('log')
    ax_uw.set_xlim(100, frqMax)
    if v == 0:
        ax_uw.set_ylabel('Elevation (deg)', fontsize=fs)

    # --- Residual Phase Plot (Row 3) ---
    ResidualPhase = UnwrappedPhase - (slope * frq_ds[np.newaxis, :] + intercept - np.round(intercept / (2 * np.pi)) * 2 * np.pi)

    res_lim = np.percentile(np.abs(ResidualPhase), 98)
    ax_res = axes[3, v]
    pcm_res = ax_res.pcolormesh(frq_ds, Th_plot_ds * 180 / np.pi, ResidualPhase, cmap='seismic', vmin=-res_lim, vmax=res_lim, shading='auto', rasterized=True)
    pcm_resphase_list.append(pcm_res)
    norm_res = plt.Normalize(-res_lim, res_lim)
    res_colors = plt.get_cmap('seismic')(norm_res(ResidualPhase)).reshape(-1, 4)
    res_colors[:, 3] = alpha
    pcm_res.set_array(None)
    pcm_res.set_facecolors(res_colors)
    ax_res.set_title(f'V{NumViolon[v]} $\\Delta t$={common_delay_ms:.2f}ms', fontsize=fs)
    ax_res.tick_params(labelsize=fs)
    ax_res.set_xscale('log')
    ax_res.set_xlim(100, frqMax)
    if v == 0:
        ax_res.set_ylabel('Res. Phase (rad)', fontsize=fs)

    # --- Wrapped Residual Phase Plot (Row 4) ---
    ax_wrapres = axes[4, v]
    WrappedResidualPhase = np.angle(np.exp(1j * ResidualPhase))
    pcm_wrapres = ax_wrapres.pcolormesh(frq_ds, Th_plot_ds * 180 / np.pi, WrappedResidualPhase, cmap='hsv', vmin=-np.pi, vmax=np.pi, shading='auto', rasterized=True)
    pcm_wrapres_list.append(pcm_wrapres)
    norm_wrapres = plt.Normalize(-np.pi, np.pi)
    wrapres_colors = plt.get_cmap('hsv')(norm_wrapres(WrappedResidualPhase)).reshape(-1, 4)
    wrapres_colors[:, 3] = alpha
    pcm_wrapres.set_array(None)
    pcm_wrapres.set_facecolors(wrapres_colors)
    ax_wrapres.set_title(f'V{NumViolon[v]} Wrp. Res.', fontsize=fs)
    ax_wrapres.set_xlabel('Frequency (Hz)', fontsize=fs)
    ax_wrapres.tick_params(labelsize=fs)
    ax_wrapres.set_xscale('log')
    ax_wrapres.set_xlim(100, frqMax)
    if v == 0:
        ax_wrapres.set_ylabel('Wrp. Res. (rad)', fontsize=fs)

# Direction labels on twin y-axis of last column
dir_ticks  = [-90, 0, 90, 180, 270]
dir_labels = ['Back', 'Top', 'Front', 'Bottom', 'Back']
ymin, ymax = -90, 270

for ax_row in axes[:, NbViol - 1]:
    ax2 = ax_row.twinx()
    ax2.set_ylim(ymin, ymax)
    ax2.set_yticks(dir_ticks)
    ax2.set_yticklabels(dir_labels, fontsize=fs)
    ax2.margins(y=0)
    ax2.tick_params(axis='y', length=0)
    ax_row.set_yticks(dir_ticks)

fig.colorbar(pcm_mag_list[0], ax=axes[0, :], location='right', label='Magnitude (dB)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_raw_list[0], ax=axes[1, :], location='right', label='Raw Phase (rad)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_unwrapped_list[0], ax=axes[2, :], location='right', label='Unw. Phase (rad)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_resphase_list[0], ax=axes[3, :], location='right', label='Res. Phase (rad)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_wrapres_list[0], ax=axes[4, :], location='right', label='Wrp. Res (rad)').ax.tick_params(labelsize=fs)

import os
os.makedirs('./../results/Figures', exist_ok=True)
plt.savefig('./../results/Figures/Sagittal_FFD_MagnitudeAndPhase.png', dpi=300, bbox_inches='tight')
plt.show()


# In[7]:


# Equatorial slice: Back(-90) -> Right(0) -> Front(90) -> Left(180) -> Back(270)

if 'GlobMax' not in locals() and 'FFD' in locals():
    GlobMax = np.percentile(np.abs(FFD[:, ::5, ::5]), 99.9)

print(f"Global max of |FFD| (99.9%): {GlobMax:.4e}")

import gc
gc.collect()

Ph_plot = np.linspace(-np.pi/2, 3*np.pi/2, 361) # 1-degree resolution continuous axis
Ph_eval = Ph_plot
Th_eval = np.ones_like(Ph_plot)*np.pi/2


Dirs_Eq = np.column_stack((Th_eval, Ph_eval))
NbDirs = Dirs_Eq.shape[0]
print(f"Starting Equatorial slice directivity (Dinf) computation...")

EqFFD = np.zeros((NbViol, NbDirs, NbFreqs), dtype=np.complex128)
print(f"EqFFD shape: {EqFFD.shape}, dtype: {EqFFD.dtype}")
for i in tqdm(range(NbViol), desc="Violins"):    
    EqFFD[i] = swd.compute_Dinf_from_SH_coefs_at_origin(Cmn[i], Dirs_Eq, kvect)

print("Equatorial slice FFD computation complete!")
print(f"EqFFD magnitude range: [{np.abs(EqFFD).min():.3e}, {np.abs(EqFFD).max():.3e}]")
EqFFDdB = 20*np.log10(np.abs(EqFFD)/GlobMax)
EqFFDdB[EqFFDdB > 0] = 0


# Plotting
plt.close('all') # Clear past figures from ipympl memory
gc.collect() # Free up overhead memory

# Downsample mesh for plotting to prevent MemoryErrors (QuadMesh elements scale exponentially)
ds_ph = 4
ds_f = 10
Ph_plot_ds = Ph_plot[::ds_ph]
frq_ds = frq[::ds_f]


fs = 6
fig, axes = plt.subplots(5, NbViol, figsize=(NbViol*2, 8), sharex=True, sharey=True, constrained_layout=True)
fig.suptitle('Equatorial slice', fontsize=fs+2)

pcm_mag_list = []
pcm_raw_list = []
pcm_unwrapped_list = []
pcm_resphase_list = []
pcm_wrapres_list = []

for v in range(NbViol):
    slice_MdB = EqFFDdB[v, ::ds_ph, ::ds_f]
    slice_Ang = np.angle(EqFFD[v, ::ds_ph, ::ds_f])

    # --- Magnitude Plot (Row 0) ---
    ax_mag = axes[0, v]
    pcm_mag = ax_mag.pcolormesh(frq_ds, Ph_plot_ds * 180 / np.pi, slice_MdB, cmap='inferno', vmin=-DyndB, vmax=0, shading='auto', rasterized=True)
    pcm_mag_list.append(pcm_mag)
    ax_mag.set_title(f'V{NumViolon[v]} |D| (dB)', fontsize=fs)
    ax_mag.tick_params(labelsize=fs)
    ax_mag.set_xscale('log')
    ax_mag.set_xlim(100, frqMax)
    if v == 0:
        ax_mag.set_ylabel('Azimuth (deg)', fontsize=fs)

    alpha = np.clip((slice_MdB - (-DyndB)) / DyndB, 0, 1).flatten()

    # --- Raw Phase Plot (Row 1) ---
    ax_raw = axes[1, v]
    pcm_raw = ax_raw.pcolormesh(frq_ds, Ph_plot_ds * 180 / np.pi, slice_Ang, cmap='hsv', vmin=-np.pi, vmax=np.pi, shading='auto', rasterized=True)
    pcm_raw_list.append(pcm_raw)
    norm_raw = plt.Normalize(-np.pi, np.pi)
    raw_colors = plt.get_cmap('hsv')(norm_raw(slice_Ang)).reshape(-1, 4)
    raw_colors[:, 3] = alpha
    pcm_raw.set_array(None)
    pcm_raw.set_facecolors(raw_colors)
    ax_raw.set_title(f'V{NumViolon[v]} Raw Phase', fontsize=fs)
    ax_raw.tick_params(labelsize=fs)
    ax_raw.set_xscale('log')
    ax_raw.set_xlim(100, frqMax)
    if v == 0:
        ax_raw.set_ylabel('Azimuth (deg)', fontsize=fs)

    # --- Unwrapped Phase Plot (Row 2) ---
    UnwrappedPhase = np.unwrap(slice_Ang, axis=1)

    mean_up = np.mean(UnwrappedPhase, axis=0)
    fit_mask = (frq_ds >= 500) & (frq_ds <= 5000)
    slope, intercept = np.polyfit(frq_ds[fit_mask], mean_up[fit_mask], 1)
    common_delay_ms = (slope / (2 * np.pi)) * 1000

    # Make unwrapped phase start at 0 for f=0
    UnwrappedPhase -= np.round(intercept / (2 * np.pi)) * 2 * np.pi

    ep_lim = np.percentile(np.abs(UnwrappedPhase), 98)
    ax_uw = axes[2, v]
    pcm_uw = ax_uw.pcolormesh(frq_ds, Ph_plot_ds * 180 / np.pi, UnwrappedPhase, cmap='seismic', vmin=-ep_lim, vmax=ep_lim, shading='auto', rasterized=True)
    pcm_unwrapped_list.append(pcm_uw)
    norm_uw = plt.Normalize(-ep_lim, ep_lim)
    uw_colors = plt.get_cmap('seismic')(norm_uw(UnwrappedPhase)).reshape(-1, 4)
    uw_colors[:, 3] = alpha
    pcm_uw.set_array(None)
    pcm_uw.set_facecolors(uw_colors)
    ax_uw.set_title(f'V{NumViolon[v]} Unw. Phase', fontsize=fs)
    ax_uw.tick_params(labelsize=fs)
    ax_uw.set_xscale('log')
    ax_uw.set_xlim(100, frqMax)
    if v == 0:
        ax_uw.set_ylabel('Azimuth (deg)', fontsize=fs)

    # --- Residual Phase Plot (Row 3) ---
    ResidualPhase = UnwrappedPhase - (slope * frq_ds[np.newaxis, :] + intercept - np.round(intercept / (2 * np.pi)) * 2 * np.pi)

    res_lim = np.percentile(np.abs(ResidualPhase), 98)
    ax_res = axes[3, v]
    pcm_res = ax_res.pcolormesh(frq_ds, Ph_plot_ds * 180 / np.pi, ResidualPhase, cmap='seismic', vmin=-res_lim, vmax=res_lim, shading='auto', rasterized=True)
    pcm_resphase_list.append(pcm_res)
    norm_res = plt.Normalize(-res_lim, res_lim)
    res_colors = plt.get_cmap('seismic')(norm_res(ResidualPhase)).reshape(-1, 4)
    res_colors[:, 3] = alpha
    pcm_res.set_array(None)
    pcm_res.set_facecolors(res_colors)
    ax_res.set_title(f'V{NumViolon[v]} $\\Delta t$={common_delay_ms:.2f}ms', fontsize=fs)
    ax_res.tick_params(labelsize=fs)
    ax_res.set_xscale('log')
    ax_res.set_xlim(100, frqMax)
    if v == 0:
        ax_res.set_ylabel('Res. Phase (rad)', fontsize=fs)

    # --- Wrapped Residual Phase Plot (Row 4) ---
    ax_wrapres = axes[4, v]
    WrappedResidualPhase = np.angle(np.exp(1j * ResidualPhase))
    pcm_wrapres = ax_wrapres.pcolormesh(frq_ds, Ph_plot_ds * 180 / np.pi, WrappedResidualPhase, cmap='hsv', vmin=-np.pi, vmax=np.pi, shading='auto', rasterized=True)
    pcm_wrapres_list.append(pcm_wrapres)
    norm_wrapres = plt.Normalize(-np.pi, np.pi)
    wrapres_colors = plt.get_cmap('hsv')(norm_wrapres(WrappedResidualPhase)).reshape(-1, 4)
    wrapres_colors[:, 3] = alpha
    pcm_wrapres.set_array(None)
    pcm_wrapres.set_facecolors(wrapres_colors)
    ax_wrapres.set_title(f'V{NumViolon[v]} Wrp. Res.', fontsize=fs)
    ax_wrapres.set_xlabel('Frequency (Hz)', fontsize=fs)
    ax_wrapres.tick_params(labelsize=fs)
    ax_wrapres.set_xscale('log')
    ax_wrapres.set_xlim(100, frqMax)
    if v == 0:
        ax_wrapres.set_ylabel('Wrp. Res. (rad)', fontsize=fs)


# Direction labels on twin y-axis of last column
dir_ticks  = [-90, 0, 90, 180, 270]
dir_labels = ['Back', 'Right', 'Front', 'Left', 'Back']
ymin, ymax = -90, 270

for ax_row in axes[:, NbViol - 1]:
    ax2 = ax_row.twinx()
    ax2.set_ylim(ymin, ymax)
    ax2.set_yticks(dir_ticks)
    ax2.set_yticklabels(dir_labels, fontsize=fs)
    ax2.margins(y=0)
    ax2.tick_params(axis='y', length=0)
    ax_row.set_yticks(dir_ticks)

fig.colorbar(pcm_mag_list[0], ax=axes[0, :], location='right', label='Magnitude (dB)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_raw_list[0], ax=axes[1, :], location='right', label='Raw Phase (rad)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_unwrapped_list[0], ax=axes[2, :], location='right', label='Unw. Phase (rad)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_resphase_list[0], ax=axes[3, :], location='right', label='Res. Phase (rad)').ax.tick_params(labelsize=fs)
fig.colorbar(pcm_wrapres_list[0], ax=axes[4, :], location='right', label='Wrp. Res (rad)').ax.tick_params(labelsize=fs)

import os
os.makedirs('./../results/Figures', exist_ok=True)
plt.savefig('./../results/Figures/Equatorial_FFD_MagnitudeAndPhase.png', dpi=300, bbox_inches='tight')
plt.show()


# In[8]:


# Compute coherent sum according to frequency
SagCoh = np.sum(SagFFD, axis=2)
EqCoh = np.sum(EqFFD, axis=2)

# Compute delay (unwrapped phase divided by 2*pi*f) summed over frequencies
SagPhase_unw = np.unwrap(np.angle(SagFFD), axis=2)
SagDelay = np.sum(SagPhase_unw / (2 * np.pi * frq), axis=2)

EqPhase_unw = np.unwrap(np.angle(EqFFD), axis=2)
EqDelay = np.sum(EqPhase_unw / (2 * np.pi * frq), axis=2)

GlobMaxCoh = max(np.max(np.abs(SagCoh)), np.max(np.abs(EqCoh)))
DynCoh = 60 # Dynamic range in dB for polar plot

scale_violin = 150  # adjust this to scale the violin mesh drawing

fig, axes = plt.subplots(2, NbViol, figsize=(NbViol*2.5, 6), subplot_kw={'projection': 'polar'}, constrained_layout=True)
fig.suptitle('Coherent Polar Directivity', fontsize=fs+4)
from scipy.ndimage import median_filter

for v in range(NbViol):
    for row, (coh_data, delay_data, angles, plane_name) in enumerate([(SagCoh[v], SagDelay[v], Th_plot, "Sagittal"), (EqCoh[v], EqDelay[v], Ph_plot, "Equatorial")]):
        ax = axes[row, v]

        mag_dB = 20 * np.log10(np.abs(coh_data) / GlobMaxCoh)
        mag_dB = np.clip(mag_dB, -DynCoh, 0)

        # Apply median filter to the residual delay and center it
        phase = median_filter(delay_data, size=5, mode='wrap')
        phase -= np.round(np.mean(phase) / (2 * np.pi)) * 2 * np.pi

        ep_lim = np.percentile(np.abs(phase), 98)
        if ep_lim == 0: ep_lim = 1e-6
        phase = np.angle(coh_data)
        # Plot as a scatter to avoid LineCollection discontinuities
        ax.plot(angles, mag_dB, color='k', linewidth=0.5, zorder=1) # optional thin line back
        sc = ax.scatter(angles, mag_dB, c=phase, cmap='seismic', norm=plt.Normalize(-ep_lim, ep_lim), s=15, zorder=2)

        ax.set_ylim(-DynCoh, 0)
        ax.set_ylim(-DynCoh, 0)
        ax.set_yticks([-60, -40, -20, 0])
        ax.set_yticklabels(['-60', '-40', '-20', '0dB'], fontsize=fs-1)

        # Ensure polar plot spans full 2pi radians
        ax.set_xlim(0, 2*np.pi)

        if row == 0:
            # Sagittal: 0 at Top (N), 90 Front (E)
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2])
            ax.set_xticklabels(['Top', 'Front', 'Bottom', 'Back'], fontsize=fs)
            ax.set_title(f'V{NumViolon[v]} {plane_name}', fontsize=fs+2)
            # Draw Violin Mesh Outline (XZ Plane)
            if 'vertices' in locals() and 'faces' in locals():
                r_xz = np.hypot(vertices[:,0], vertices[:,2])
                r_xz_scaled = (r_xz * scale_violin) - DynCoh
                # Angle from Z (Top) to -X (to turn front-to-back)
                th_xz = np.arctan2(-vertices[:,0], vertices[:,2])
                ax.triplot(th_xz, r_xz_scaled, triangles=faces, color='k', alpha=0.5, linewidth=0.3)

        else:
            # Equatorial: 0 at Right (E), 90 Front (N)
            ax.set_theta_zero_location('E')
            ax.set_theta_direction(1)
            ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2])
            ax.set_xticklabels(['Right', 'Front', 'Left', 'Back'], fontsize=fs)
            ax.set_title(f'V{NumViolon[v]} {plane_name}', fontsize=fs+2)
            # Draw Violin Mesh Outline (XY Plane)
            if 'vertices' in locals() and 'faces' in locals():
                r_xy = np.hypot(vertices[:,0], vertices[:,1])
                r_xy_scaled = (r_xy * scale_violin) - DynCoh
                # Angle from -Y (Right) to -X (to turn front-to-back)
                th_xy = np.arctan2(-vertices[:,0], -vertices[:,1])
                ax.triplot(th_xy, r_xy_scaled, triangles=faces, color='k', alpha=0.5, linewidth=0.3)

cbar = fig.colorbar(sc, ax=axes, location='right', label='Res. Delay (s)', shrink=0.8)
cbar.ax.tick_params(labelsize=fs)

import os
os.makedirs('./../results/Figures', exist_ok=True)
plt.savefig('./../results/Figures/Coherent_Polar_Directivity.png', dpi=300, bbox_inches='tight')
plt.show()


# In[9]:


# --- 3D Balloon plots of Coherent Sum ---

plt.close('all')
import gc
gc.collect()

# Define a regular spherical grid for 3D surfaces
n_th, n_ph = 45, 90
th_1d = np.linspace(0, np.pi, n_th)
ph_1d = np.linspace(0, 2*np.pi, n_ph)
Th_surf, Ph_surf = np.meshgrid(th_1d, ph_1d)
Dirs_surf = np.column_stack((Th_surf.ravel(), Ph_surf.ravel()))

print("Computing 3D coherent summary for balloons...")
Coh_3D = np.zeros((NbViol, len(Dirs_surf)), dtype=np.complex128)
Phase_3D = np.zeros((NbViol, len(Dirs_surf)))

for v in tqdm(range(NbViol), desc="Violins 3D balloons"):
    # Calculate directly over frequencies and sum to save memory
    FFD_v = swd.compute_Dinf_from_SH_coefs_at_origin(Cmn[v], Dirs_surf, kvect)
    Coh_3D[v] = np.sum(FFD_v, axis=1)

    # Unwrap the phase across frequencies, divide by 2*pi*f to get delay, then sum
    unwrapped_phase = np.unwrap(np.angle(FFD_v), axis=1)
    Phase_3D[v] = np.sum(unwrapped_phase / (2 * np.pi * frq), axis=1)

    del FFD_v
    gc.collect()

# Normalize and convert to dB
GlobMax3D = np.max(np.abs(Coh_3D))
DynCoh_3D = 60 # dB dynamic range

fig = plt.figure(figsize=(10, 6))
fig.suptitle('3D Balloons of Coherent Sum\n(Radius: |D| dB, Color: Unwrapped Residual Phase)', fontsize=fs+6)

for v in range(NbViol):
    ax = fig.add_subplot(2, int(np.ceil(NbViol/2)), v+1, projection='3d')

    coh_data_v = Coh_3D[v].reshape(n_ph, n_th)

    from scipy.ndimage import median_filter

    # Use the phase that was unwrapped across frequencies before summing (which is a sum of delays, divide by NbFreqs to get actual delay)
    # Wait, let's properly get the mean delay
    delay_map = Phase_3D[v].reshape(n_ph, n_th) / len(frq)

    # Common delay is the mean over the sphere (or just simple mean)
    common_delay = np.mean(delay_map)
    common_delay_ms = common_delay * 1000

    # Subtract common delay to get residual delay
    phase = delay_map - common_delay

    # Apply a spherical 2D median filter over the residual delay map
    # mode='wrap' wraps the azimuth correctly (axis 0)
    phase = median_filter(phase, size=(5, 5), mode='wrap')

    # Calculate radius R as magnitude in dB, shifted by dynamic range so origin is at -DynCoh_3D
    R = 20 * np.log10(np.abs(coh_data_v) / GlobMax3D)
    R = np.clip(R, -DynCoh_3D, 0) + DynCoh_3D

    # Convert to Cartesian coordinates for 3D plotting
    X = R * np.sin(Th_surf) * np.cos(Ph_surf)
    Y = R * np.sin(Th_surf) * np.sin(Ph_surf)
    Z = R * np.cos(Th_surf)

    # Normalize colormap dynamically for the unwrapped phase
    ep_lim = np.percentile(np.abs(phase), 98)
    if ep_lim == 0: ep_lim = 1e-6
    norm = plt.Normalize(-ep_lim, ep_lim)
    colors = plt.cm.seismic(norm(phase))

    surf = ax.plot_surface(X, Y, Z, facecolors=colors, rstride=1, cstride=1, antialiased=True, shade=False)

    ax.set_title(f'V{NumViolon[v]}\n$\\Delta t$ = {common_delay_ms:.2f} ms', fontsize=fs+2)
    ax.set_box_aspect([1,1,1]) # Equal aspect ratio

    # Remove axis ticks for clear balloon view
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    # Orient the view
    ax.view_init(elev=20, azim=45)

# Add a colorbar for the unwrapped phase using the last violin's limits
m = plt.cm.ScalarMappable(cmap='seismic', norm=norm)
m.set_array(phase)
cbar = fig.colorbar(m, ax=fig.get_axes(), shrink=0.6, location='right', label='Res. Delay (s)')
cbar.ax.tick_params(labelsize=fs)

import os
os.makedirs('./../results/Figures', exist_ok=True)
plt.savefig('./../results/Figures/3D_Balloons_CoherentSum.png', dpi=300, bbox_inches='tight')
plt.show()


# In[ ]:


# --- Time Variation of Pressure Field (Pulse Response) in Sagittal and Equatorial Planes ---
# Only one violin is computed at full grid resolution.

import gc
from scipy.interpolate import RegularGridInterpolator

plt.close('all')
gc.collect()

# ---------------------------------------------------------------
# Select violin
# ---------------------------------------------------------------
v_idx = 0   # change to 0..NbViol-1

# ---------------------------------------------------------------
# IFFT setup
# ---------------------------------------------------------------
df = frq[1] - frq[0]
N_freqs = int(frqMax / df) + 1
idx_start = int(frq[0] / df)
N_fft = (N_freqs - 1) * 2
fs_ir = 2 * frqMax
t_axis = np.arange(N_fft) / fs_ir
r_axis_full = C * t_axis

grid_res = 1000

R_min = 1.0
R_max = min(C * t_axis[-1], 5.0)
r_min_idx = np.searchsorted(r_axis_full, R_min)
r_max_idx = np.searchsorted(r_axis_full, R_max)

r_ann = r_axis_full[r_min_idx:r_max_idx]
n_r = min(len(r_ann), grid_res)
r_sel = np.round(np.linspace(0, len(r_ann) - 1, n_r)).astype(int)
r_axis = r_ann[r_sel]
r_abs_idx = r_min_idx + r_sel

print(f"Violin V{NumViolon[v_idx]}, R in [{R_min:.1f}, {R_max:.1f}] m, radial samples={len(r_axis)}")

H_sag = np.zeros((len(Th_plot), N_freqs), dtype=complex)
H_sag[:, idx_start:idx_start + len(frq)] = SagFFD[v_idx]
ir_sag = np.fft.irfft(H_sag, n=N_fft, axis=1)[:, r_abs_idx]   # [361, n_r]

H_eq = np.zeros((len(Ph_plot), N_freqs), dtype=complex)
H_eq[:, idx_start:idx_start + len(frq)] = EqFFD[v_idx]
ir_eq = np.fft.irfft(H_eq,  n=N_fft, axis=1)[:, r_abs_idx]    # [361, n_r]

# ---------------------------------------------------------------
# Cartesian grid
# ---------------------------------------------------------------
x_lin = np.linspace(-R_max, R_max, grid_res)
y_lin = np.linspace(-R_max, R_max, grid_res)
X, Y = np.meshgrid(x_lin, y_lin)
R_grid = np.hypot(X, Y)
mask = (R_grid >= R_min) & (R_grid <= R_max)

Th_grid = np.arctan2(X, Y)
Th_grid[Th_grid < Th_plot[0]] += 2 * np.pi
Ph_grid = np.arctan2(Y, X)
Ph_grid[Ph_grid < Ph_plot[0]] += 2 * np.pi

# Sagittal (XZ): plot-X = 3D-X (Front+/Back-), plot-Y = 3D-Z (Top+/Bottom-)
#   Th_plot=0->Top(+Z), Th_plot=pi/2->Front(+X)  => angle = arctan2(plot_X, plot_Y)
pts_sag = np.stack((Th_grid.ravel(), R_grid.ravel()), axis=-1)

# Equatorial (XY): plot-X = 3D-X (Right+/Left-), plot-Y = 3D-Y (Front+/Back-)
#   Ph_plot=0->Right(+X), Ph_plot=pi/2->Front(+Y)  => angle = arctan2(plot_Y, plot_X)
pts_eq  = np.stack((Ph_grid.ravel(), R_grid.ravel()), axis=-1)

f_sag = RegularGridInterpolator((Th_plot, r_axis), ir_sag, bounds_error=False, fill_value=0)
f_eq  = RegularGridInterpolator((Ph_plot, r_axis), ir_eq,  bounds_error=False, fill_value=0)

ir_s = f_sag(pts_sag).reshape(X.shape)
ir_s[~mask] = np.nan
vmax_s = np.nanpercentile(np.abs(ir_s), 99)
if vmax_s == 0: vmax_s = 1e-6

ir_e = f_eq(pts_eq).reshape(X.shape)
ir_e[~mask] = np.nan
vmax_e = np.nanpercentile(np.abs(ir_e), 99)
if vmax_e == 0: vmax_e = 1e-6

# ---------------------------------------------------------------
# Plot: one large figure, Sagittal left / Equatorial right
# Sagittal:  horiz = Front(+X)/Back(-X),   vert = Top(+Z)/Bottom(-Z)
# Equatorial: horiz = Right(+X)/Left(-X),  vert = Front(+Y)/Back(-Y)
# ---------------------------------------------------------------
fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(11, 6), constrained_layout=True)
fig.suptitle(
    f'V{NumViolon[v_idx]} Spatial Pulse Response  (R in [{R_min:.0f} - {R_max:.1f}] m)',
    fontsize=fs + 4)

pcm_s = ax_s.pcolormesh(X, Y, ir_s, cmap='seismic',
                         vmin=-vmax_s, vmax=vmax_s, shading='nearest', rasterized=True)
ax_s.set_title('Sagittal (XZ)', fontsize=fs + 2)
ax_s.set_aspect('equal')
ax_s.set_xlabel('Front (+X) / Back (-X)  [m]', fontsize=fs)
ax_s.set_ylabel('Top (+Z) / Bottom (-Z)  [m]', fontsize=fs)
ax_s.tick_params(labelsize=fs)
if 'vertices' in locals() and 'faces' in locals():
    # plot-X = 3D-X (front/back), plot-Y = 3D-Z (up/down)
    ax_s.triplot(vertices[:, 0], vertices[:, 2], triangles=faces,
                 color='k', alpha=0.35, linewidth=0.2)
fig.colorbar(pcm_s, ax=ax_s, shrink=0.7, label='Pressure (a.u.)').ax.tick_params(labelsize=fs)

pcm_e = ax_e.pcolormesh(X, Y, ir_e, cmap='seismic',
                         vmin=-vmax_e, vmax=vmax_e, shading='nearest', rasterized=True)
ax_e.set_title('Equatorial (XY)', fontsize=fs + 2)
ax_e.set_aspect('equal')
ax_e.set_xlabel('Right (+X) / Left (-X)  [m]', fontsize=fs)
ax_e.set_ylabel('Front (+Y) / Back (-Y)  [m]', fontsize=fs)
ax_e.tick_params(labelsize=fs)
if 'vertices' in locals() and 'faces' in locals():
    # plot-X = 3D-X (right/left), plot-Y = 3D-Y (front/back)
    ax_e.triplot(vertices[:, 0], vertices[:, 1], triangles=faces,
                 color='k', alpha=0.35, linewidth=0.2)
fig.colorbar(pcm_e, ax=ax_e, shrink=0.7, label='Pressure (a.u.)').ax.tick_params(labelsize=fs)

import os
os.makedirs('./../results/Figures', exist_ok=True)
plt.savefig(f'./../results/Figures/Spatial_Pulse_Response_V{NumViolon[v_idx]}.png', dpi=200, bbox_inches='tight')
plt.show()


# In[11]:


# --- Acoustic Energy (pressure squared) in Sagittal and Equatorial Planes ---
# Requires ir_s, ir_e, X, Y, mask, vertices, faces, v_idx from the previous cell.

E_s = ir_s ** 2   # [grid_res, grid_res], NaN outside annulus
E_e = ir_e ** 2

vmax_Es = np.nanpercentile(E_s, 99.5)
if vmax_Es == 0: vmax_Es = 1e-12
vmax_Ee = np.nanpercentile(E_e, 99.5)
if vmax_Ee == 0: vmax_Ee = 1e-12

fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(11, 6), constrained_layout=True)
fig.suptitle(
    f'V{NumViolon[v_idx]} Acoustic Energy  (R in [{R_min:.0f} - {R_max:.1f}] m)',
    fontsize=fs + 4)

pcm_s = ax_s.pcolormesh(X, Y, E_s, cmap='hot',
                         vmin=0, vmax=vmax_Es, shading='nearest', rasterized=True)
ax_s.set_title('Sagittal (XZ)', fontsize=fs + 2)
ax_s.set_aspect('equal')
ax_s.set_xlabel('Front (+X) / Back (-X)  [m]', fontsize=fs)
ax_s.set_ylabel('Top (+Z) / Bottom (-Z)  [m]', fontsize=fs)
ax_s.tick_params(labelsize=fs)
if 'vertices' in locals() and 'faces' in locals():
    ax_s.triplot(vertices[:, 0], vertices[:, 2], triangles=faces,
                 color='w', alpha=0.4, linewidth=0.2)
fig.colorbar(pcm_s, ax=ax_s, shrink=0.7, label='Energy (a.u.)').ax.tick_params(labelsize=fs)

pcm_e = ax_e.pcolormesh(X, Y, E_e, cmap='hot',
                         vmin=0, vmax=vmax_Ee, shading='nearest', rasterized=True)
ax_e.set_title('Equatorial (XY)', fontsize=fs + 2)
ax_e.set_aspect('equal')
ax_e.set_xlabel('Right (+X) / Left (-X)  [m]', fontsize=fs)
ax_e.set_ylabel('Front (+Y) / Back (-Y)  [m]', fontsize=fs)
ax_e.tick_params(labelsize=fs)
if 'vertices' in locals() and 'faces' in locals():
    ax_e.triplot(vertices[:, 0], vertices[:, 1], triangles=faces,
                 color='w', alpha=0.4, linewidth=0.2)
fig.colorbar(pcm_e, ax=ax_e, shrink=0.7, label='Energy (a.u.)').ax.tick_params(labelsize=fs)

import os
os.makedirs('./../results/Figures', exist_ok=True)
plt.savefig(f'./../results/Figures/Spatial_Acoustic_Energy_V{NumViolon[v_idx]}.png', dpi=200, bbox_inches='tight')
plt.show()

