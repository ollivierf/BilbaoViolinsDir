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

for v in range(6):
    path = os.path.join(RESULTS, f'violin_{v}_optim_{MAX_ORDER}.npz')
    if not os.path.exists(path):
        continue

    print(f"Plotting Violin {v}...")
    data = np.load(path)
    freqs = data['freqs']
    Lcv = data['Lcv_all']
    Lsh = data['Lsh_all']
    opt_orders = data['orders']
    vname = str(data['violin_name'])
    
    Norders = Lcv.shape[1]
    orders = np.arange(Norders)
    
    # Decimate to avoid plot hanging
    d = 1   # Plot every 4th frequency          
    freqs_d = freqs[::d]
    Lcv_d = Lcv[::d, :]
    Lsh_d = Lsh[::d, :]
    opt_orders_d = opt_orders[::d]
    
    # Allow color scales to expand to the max error size if > 1
    vmax_val = 1.1

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    im1 = axes[0].pcolormesh(freqs_d, orders, Lcv_d.T, shading='nearest', cmap='viridis', vmax=vmax_val, vmin=0)
    axes[0].plot(freqs_d, opt_orders_d, color='red', linewidth=1, alpha=0.8, label='Opt. Order')
    axes[0].legend(loc='upper left')
    axes[0].set_title(f'Violin {v} (ID: {vname}) - Cross-Validation Error $L_{{cv}}$')
    axes[0].set_ylabel('SH Order')
    axes[0].set_xscale('log')
    axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '{:g}'.format(y)))
    axes[0].grid(True, which='both', axis='both', color='white', linestyle=':', linewidth=0.5, alpha=0.6)
    axes[0].set_axisbelow(False)
    fig.colorbar(im1, ax=axes[0], label='$L_{cv}$')

    im2 = axes[1].pcolormesh(freqs_d, orders, Lsh_d.T, shading='nearest', cmap='viridis', vmax=vmax_val, vmin=0)
    axes[1].plot(freqs_d, opt_orders_d, color='red', linewidth=1, alpha=0.8, label='Opt. Order')
    axes[1].legend(loc='upper left')
    axes[1].set_title(f'Violin {v} (ID: {vname}) - Full Array Error $L_{{sh}}$')
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('SH Order')
    axes[1].set_xscale('log')
    axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: '{:g}'.format(y)))
    axes[1].grid(True, which='both', axis='both', color='white', linestyle=':', linewidth=0.5, alpha=0.6)
    axes[1].set_axisbelow(False)
    fig.colorbar(im2, ax=axes[1], label='$L_{sh}$')

    plt.tight_layout()
    out = os.path.join(FIGURES, f'L_heatmaps_violin_{v}_{vname}_{MAX_ORDER}.png')
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"Saved {out}")
