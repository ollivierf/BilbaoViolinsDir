import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--max_order', type=int, default=15)
args = parser.parse_args()
MAX_ORDER = args.max_order

RESULTS = 'results'
FIGURES = os.path.join(RESULTS, 'Figures')
os.makedirs(FIGURES, exist_ok=True)

# First pass to find global maximum error for uniform color scale
global_vmax_cv = 1.0
global_vmax_sh = 1.0

for v in range(6):
    path = os.path.join(RESULTS, f'violin_{v}_optim_{MAX_ORDER}.npz')
    if os.path.exists(path):
        data = np.load(path)
        global_vmax_cv = max(global_vmax_cv, np.nanmax(data['Lcv_all']))
        global_vmax_sh = max(global_vmax_sh, np.nanmax(data['Lsh_all']))

global_vmax = 1.1
print(f"Global max error: {global_vmax:.2f}")

fig, axes = plt.subplots(2, 6, figsize=(24, 8), sharex=True, sharey=True)

for v in range(6):
    path = os.path.join(RESULTS, f'violin_{v}_optim_{MAX_ORDER}.npz')
    if not os.path.exists(path):
        print(f"File not found: {path}")
        continue

    data = np.load(path)
    freqs = data['freqs']
    Lcv = data['Lcv_all']
    Lsh = data['Lsh_all']
    opt_orders = data['orders']
    vname = str(data['violin_name'])
    
    Norders = Lcv.shape[1]
    orders = np.arange(Norders)
    
    freqs_d = freqs[::2]
    Lcv_d = Lcv[::2, :]
    Lsh_d = Lsh[::2, :]
    opt_orders_d = opt_orders[::2]

    ax_cv = axes[0, v]
    ax_sh = axes[1, v]
    
    im_cv = ax_cv.pcolormesh(freqs_d, orders, Lcv_d.T, shading='nearest', cmap='viridis', vmax=global_vmax, vmin=0)
    ax_cv.plot(freqs_d, opt_orders_d, color='red', linewidth=0.5, alpha=0.8, label='Opt. Order')
    
    if v == 0:
        ax_cv.legend(loc='upper right', fontsize='small')
        
    ax_cv.set_title(f'Violin ID: {vname}')
    ax_cv.set_xscale('log')
    
    ax_cv.xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '{:g}'.format(y)))
    ax_cv.grid(True, which='both', axis='both', color='white', linestyle=':', linewidth=0.5, alpha=0.6)
    ax_cv.set_axisbelow(False)
    
    if v == 0:
        ax_cv.set_ylabel('SH Order\n($L_{cv}$)')

    im_sh = ax_sh.pcolormesh(freqs_d, orders, Lsh_d.T, shading='nearest', cmap='viridis', vmax=global_vmax, vmin=0)
    ax_sh.plot(freqs_d, opt_orders_d, color='red', linewidth=0.5, alpha=0.8, label='Opt. Order')
    ax_sh.set_xscale('log')
    ax_sh.set_xlabel('Frequency (Hz)')
    ax_sh.xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '{:g}'.format(y)))
    ax_sh.grid(True, which='both', axis='both', color='white', linestyle=':', linewidth=0.5, alpha=0.6)
    ax_sh.set_axisbelow(False)

    if v == 0:
        ax_sh.set_ylabel('SH Order\n($L_{sh}$)')
        
    for label in ax_sh.get_xticklabels():
        label.set_rotation(45)

cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
fig.colorbar(im_cv, cax=cbar_ax, label='Reconstruction Error')

plt.subplots_adjust(left=0.05, right=0.90, top=0.9, bottom=0.15, wspace=0.1, hspace=0.1)

out = os.path.join(FIGURES, f'L_heatmapsAll_{MAX_ORDER}.png')
plt.savefig(out, dpi=300)
plt.close()
print(f"Saved {out}")
