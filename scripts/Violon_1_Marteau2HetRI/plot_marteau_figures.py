import argparse
import numpy as np
import scipy.signal as sig
import os, sys, re
import matplotlib.pyplot as plt
import matplotlib.gridspec as mgs
from mpl_toolkits.axes_grid1 import make_axes_locatable

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_dir', type=str, required=True)
    parser.add_argument('--nb_violins', type=int, default=6)
    args = parser.parse_args()

    project_dir = args.project_dir
    nb_violins = args.nb_violins
    
    out_dir = os.path.join(project_dir, 'results/Figures')
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Load data from the tmp directory to get the Frames and the exact order
    tmp_dir = os.path.join(project_dir, 'results/tmp_marteau2hetri')
    dat_files = np.load(os.path.join(tmp_dir, 'DatFiles_order.npy'))
    NumViolon = [int(re.findall(r'\d+', f)[0]) for f in dat_files]

    # Load merged FRFs and RIs
    frf_path = os.path.join(project_dir, 'results/ViolinsFRFsAndRIs.npz')
    data = np.load(frf_path)
    frq = data['frq']
    Cohm = data['Cohm']
    Hhm = data['Hhm']
    RIhm = data['RIhm']
    
    # We also need Frames for plots (load them from tmp_dir)
    NbPings, WinLen, NbMems = 5, 10000, 256
    Fe = 50000
    iDly = 5
    
    FramesHmr = np.zeros((nb_violins, NbPings, WinLen, 1), dtype=np.float32)
    FramesMms = np.zeros((nb_violins, NbPings, WinLen, NbMems), dtype=np.float32)
    
    for v in range(nb_violins):
        tmp_data = np.load(os.path.join(tmp_dir, f'Violin_{v}.npz'))
        FramesHmr[v] = tmp_data['FramesHmr']
        FramesMms[v] = tmp_data['FramesMms']

    # --- Plot Setup ---
    tW = np.arange(WinLen)/Fe
    tWMax = 0.02
    lenWHmr = 200
    RectTukeyWin = sig.windows.tukey(2*lenWHmr, alpha=0.5)[lenWHmr:]
    RectTukeyWin = np.hstack((RectTukeyWin, np.zeros(WinLen-lenWHmr)))
    
    # --- Figure 1: Envelopes ---
    fig, ax = plt.subplots(nb_violins, 1, figsize=(10,10)) 
    for nv in range(nb_violins):
        ax2 = ax[nv].twinx()
        ax[nv].plot(1000*tW, FramesHmr[nv, :, :, 0].T, 'k', lw=0.5)
        ax[nv].plot(1000*tW, 10*RectTukeyWin, 'r', lw=0.5)
        ax2.plot(1000*tW, FramesMms[nv, :, :, 0].T, 'darkgrey', lw=0.5)
        
        ax[nv].set_xlim([0, 1000*tWMax])
        ax[nv].text(1000*tWMax, 10, f'Violin #{NumViolon[nv]}   ', fontsize=12, ha='right')
        ax[nv].set_ylim([-20, 20])
        ax[nv].set_ylabel('Force (N)')
        ax2.set_ylim([-2.5, 2.5])
        ax2.set_ylabel('Ac. pressure (Pa)', color='darkgrey')
        ax[nv].grid(True, linestyle=':', alpha=0.6)
        
        if nv < nb_violins - 1:
            ax[nv].set_xticklabels([])
        else:    
            ax[nv].set_xlabel('Time (ms)')
            
        ax[nv].xaxis.set_ticks_position('bottom')
        ax[nv].yaxis.set_ticks_position('left')
        ax2.yaxis.set_ticks_position('right')
        ax2.tick_params(axis='y', labelcolor='darkgrey')
        
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'Marteau_Envelopes.png'), dpi=150)
    plt.close(fig)

    # --- Figures 30-33: FRFs and RIs ---
    frqMax = 12500
    Dyn = 50
    iViol, iFreq, nm_maxLvl = np.unravel_index(np.argmax(np.abs(Hhm)), Hhm.shape)
    nm_1m = 15

    fig30, ax30 = plt.subplots(nb_violins, 1, figsize=(8,8))
    fig31, ax31 = plt.subplots(nb_violins, 1, figsize=(8,8))
    fig32, ax32 = plt.subplots(nb_violins, 1, figsize=(8,8))
    fig33, ax33 = plt.subplots(nb_violins, 1, figsize=(8,8))

    VGlobalMax = np.abs(Hhm[iViol, iFreq, nm_1m])
    VGlobalMaxdB = 20*np.log10(VGlobalMax)

    for nv in range(nb_violins):
        extent = [frq[0], frq[-1], 0, NbMems]
        ax30[nv].imshow(100*Cohm[nv,:,:].T, extent=extent, aspect='auto', origin='lower', cmap='Greys_r', interpolation='none')
        ax30[nv].set_xscale('log')
        ax30[nv].set_xlim([100, frqMax])
        ax30[nv].set_ylabel('Index')
        if nv < nb_violins - 1: ax30[nv].set_xticklabels([])
        else: ax30[nv].set_xlabel('Frequency (Hz)')
        
        coh31 = np.mean(Cohm[nv,:,:], axis=1)
        snr31 = 10*np.log10(np.clip(coh31, 1e-9, 1-1e-9) / (1 - np.clip(coh31, 1e-9, 1-1e-9)))
        ax31[nv].plot(frq, 100*coh31, 'k', lw=1, zorder=2)
        ax31[nv].set_xscale('log')
        ax31[nv].set_xlim([100, frqMax])
        ax31[nv].set_ylim([0, 105])
        ax31[nv].set_ylabel('Coh. (%)')
        ax31b = ax31[nv].twinx()
        ax31b.plot(frq, snr31, color='tab:blue', lw=0.8, alpha=0.7, zorder=1)
        ax31b.set_xscale('log')
        ax31b.set_xlim([100, frqMax])
        ax31b.set_ylabel('SNR (dB)', color='tab:blue')
        ax31b.tick_params(axis='y', labelcolor='tab:blue')
        if nv < nb_violins - 1: ax31[nv].set_xticklabels([])
        else: ax31[nv].set_xlabel('Frequency (Hz)')
        if not nv: ax31[nv].set_title('Average Coherence Mems/Hammer')

        ax32[nv].plot(frq, 20*np.log10(np.abs(Hhm[nv,:,nm_1m])), 'k', lw=1, zorder=2)
        ax32[nv].set_xscale('log')
        ax32[nv].set_xlim([100, frqMax])
        ax32[nv].set_ylim([VGlobalMaxdB-Dyn, VGlobalMaxdB+5])
        ax32[nv].set_ylabel('Mag (dB)')
        if nv < nb_violins - 1: ax32[nv].set_xticklabels([])
        else: ax32[nv].set_xlabel('Frequency (Hz)')
        if not nv: ax32[nv].set_title(f'FRF Mems#{nm_1m}/Ham')

        Gain = 1 / np.max(np.abs(RIhm), axis=1)[:,None,:]
        FramesMmsN = FramesMms / np.max(np.abs(FramesMms), axis=2)[:,:,None]
        RIhmN = RIhm * Gain
        
        ax33[nv].plot(1000*(tW-iDly/Fe), FramesMmsN[nv,:,:,nm_1m].T, 'r', lw=0.2)
        ax33[nv].plot(1000*tW, RIhmN[nv, :, nm_1m], 'k', lw=1, zorder=2)    
        ax33[nv].set_xlim([0, 1000*tWMax])
        ax33[nv].text(1000*tWMax, 0.5, f'Violin #{NumViolon[nv]}   ', fontsize=12, ha='right')
        if nv < nb_violins - 1: ax33[nv].set_xticklabels([])
        else: ax33[nv].set_xlabel('Time (ms)')
        if not nv: ax33[nv].set_title(f'Normalized Impulse Response Mems#{nm_1m}/Ham')

    for ax_list in (ax30, ax31, ax32, ax33):
        for ax in ax_list:
            ax.grid(True, which="major", ls="-", color='0.65')
            ax.grid(True, which="minor", ls="-", color='0.35', alpha=0.5)

    fig30.tight_layout()
    fig30.savefig(os.path.join(out_dir, 'Marteau_Coherence_2D.png'), dpi=150)
    plt.close(fig30)
    
    fig31.tight_layout()
    fig31.savefig(os.path.join(out_dir, 'Marteau_Coherence_Avg.png'), dpi=150)
    plt.close(fig31)
    
    fig32.tight_layout()
    fig32.savefig(os.path.join(out_dir, 'Marteau_FRF_Mag.png'), dpi=150)
    plt.close(fig32)
    
    fig33.tight_layout()
    fig33.savefig(os.path.join(out_dir, 'Marteau_Norm_IR.png'), dpi=150)
    plt.close(fig33)

    # --- Figure 40: Total Average FRF Random Error ---
    NbPings_total = NbPings * nb_violins
    fig40, [ax40, ax41] = plt.subplots(2, 1, figsize=(8, 6))
    frq_nz = frq[1:]
    CohAvg2D = np.mean(Cohm, axis=0)[1:, :]
    CohAvg2D_clip = np.clip(CohAvg2D, 1e-9, 1-1e-9)
    EpsH2Avg2D_dB = 10 * np.log10((1 - CohAvg2D_clip) / (NbPings_total * CohAvg2D_clip))
    X, Y = np.meshgrid(frq_nz, np.arange(NbMems))

    eps_vmin, eps_vmax = -30, 0
    mapbl = ax40.pcolormesh(X, Y, EpsH2Avg2D_dB.T, vmin=eps_vmin, vmax=eps_vmax, cmap='RdYlGn_r', shading='auto')
    ax40.set_xscale('log')
    ax40.set_xlim([100, frqMax])
    ax40.set_ylabel('Mems Index')
    ax40.set_title('Avg. Norm. FRF Random Error $\\epsilon_H^2$')
    ax40.grid(True, which="major", ls="-", color='0.65')
    ax40.grid(True, which="minor", ls="-", color='0.35', alpha=0.5)
    plt.setp(ax40.get_xticklabels(), visible=False)

    divider40 = make_axes_locatable(ax40)
    cax40 = divider40.append_axes("right", size="5%", pad=0.05)
    fig40.colorbar(mapbl, cax=cax40, label='$\\epsilon_H^2$ (dB)')

    coh41 = np.mean(Cohm, axis=(0,2))[1:]
    coh41_clip = np.clip(coh41, 1e-9, 1-1e-9)
    eps41_dB = 10 * np.log10((1 - coh41_clip) / (NbPings_total * coh41_clip))
    ax41.plot(frq_nz, eps41_dB, 'k', lw=2)
    ax41.set_xscale('log')
    ax41.set_xlim([100, frqMax])
    ax41.set_ylabel('$\\epsilon_H^2$ (dB)')
    ax41.grid(True, which="major", ls="-", color='0.65')
    ax41.grid(True, which="minor", ls="-", color='0.35', alpha=0.5)

    ax41.set_xlabel('Frequency (Hz)')
    
    fig40.tight_layout()
    fig40.savefig(os.path.join(out_dir, 'Marteau_Avg_RandomError.png'), dpi=150)
    plt.close(fig40)

    # --- Figure 50: Four-panel demonstration violin summary ---
    demo_v = 0  # index of demonstration violin (adjust as needed)
    # Representative microphone indices: top, bottom, front, side
    demo_mics_idx = [0, 64, 128, 192]  # adjust to actual spatial positions
    mic_pos_labels = ['Top', 'Bottom', 'Front', 'Side']

    Coh_demo = Cohm[demo_v, 1:, :]               # (Nf-1, NbMems)
    Coh_demo_clip = np.clip(Coh_demo, 1e-9, 1-1e-9)

    # (b) microphone-averaged coherence and SNR
    coh_avg_demo = np.mean(Coh_demo_clip, axis=1)  # (Nf-1,) averaged over mics
    snr_avg_demo = 10 * np.log10(coh_avg_demo / (1 - coh_avg_demo))

    # (c) per-channel FRF random error eps_H^2 = (1-gamma^2) / (L * gamma^2) in dB
    EpsH2_demo_dB = 10 * np.log10((1 - Coh_demo_clip) / (NbPings * Coh_demo_clip))
    eps_med = np.median(EpsH2_demo_dB, axis=1)
    eps_p05 = np.percentile(EpsH2_demo_dB, 5, axis=1)
    eps_p95 = np.percentile(EpsH2_demo_dB, 95, axis=1)

    # (d) impulse responses normalised to 0 dB at peak
    RI_demo = RIhm[demo_v]                        # (WinLen, NbMems)
    RI_peak = np.max(np.abs(RI_demo), axis=0)     # (NbMems,)
    RI_peak = np.where(RI_peak == 0, 1.0, RI_peak)

    # coherence-derived broadband noise floor per selected mic (median SNR over 100-frqMax Hz)
    i_f_lo = np.searchsorted(frq, 100)
    i_f_hi = np.searchsorted(frq, frqMax)
    noise_floors_dB = []
    for k in demo_mics_idx:
        coh_k = np.clip(Cohm[demo_v, i_f_lo:i_f_hi, k], 1e-9, 1-1e-9)
        snr_k_lin = np.median(coh_k / (1 - coh_k))
        noise_floors_dB.append(-10 * np.log10(snr_k_lin))

    fig50 = plt.figure(figsize=(12, 11))
    gs50 = mgs.GridSpec(4, 4, figure=fig50, height_ratios=[1.5, 1, 1, 1.4],
                        hspace=0.55, wspace=0.45)

    ax50a = fig50.add_subplot(gs50[0, :])
    ax50b = fig50.add_subplot(gs50[1, :])
    ax50c = fig50.add_subplot(gs50[2, :])
    ax50d = [fig50.add_subplot(gs50[3, i]) for i in range(4)]

    # (a) 2D coherence map
    X50, Y50 = np.meshgrid(frq_nz, np.arange(NbMems))
    im_a = ax50a.pcolormesh(X50, Y50, Coh_demo.T, vmin=0, vmax=1,
                            cmap='RdYlGn', shading='auto')
    ax50a.set_xscale('log')
    ax50a.set_xlim([100, frqMax])
    ax50a.set_ylabel('Microphone index')
    ax50a.set_title(f'(a) Coherence $\\gamma_k^2(\\omega)$ — Violin #{NumViolon[demo_v]}')
    plt.setp(ax50a.get_xticklabels(), visible=False)
    ax50a.grid(True, which="major", ls="-", color='0.65', alpha=0.4)
    ax50a.grid(True, which="minor", ls="-", color='0.35', alpha=0.2)
    cb_a = fig50.colorbar(im_a, ax=ax50a, fraction=0.015, pad=0.01)
    cb_a.set_label('$\\gamma_k^2$')

    # (b) averaged coherence (left axis) and SNR (right axis)
    ax50b.plot(frq_nz, 100 * coh_avg_demo, 'k', lw=1.5)
    ax50b.set_xscale('log')
    ax50b.set_xlim([100, frqMax])
    ax50b.set_ylim([0, 105])
    ax50b.set_ylabel('$\\bar{\\gamma}^2$ (%)')
    ax50b.set_title('(b) Microphone-averaged coherence and SNR')
    plt.setp(ax50b.get_xticklabels(), visible=False)
    ax50b.grid(True, which="major", ls="-", color='0.65')
    ax50b.grid(True, which="minor", ls="-", color='0.85')
    ax50b_r = ax50b.twinx()
    ax50b_r.plot(frq_nz, snr_avg_demo, color='tab:blue', lw=1, alpha=0.8)
    ax50b_r.set_xscale('log')
    ax50b_r.set_xlim([100, frqMax])
    ax50b_r.set_ylabel('SNR (dB)', color='tab:blue')
    ax50b_r.tick_params(axis='y', labelcolor='tab:blue')

    # (c) normalised FRF random error — median and 5th-95th percentile over 256 channels
    ax50c.fill_between(frq_nz, eps_p05, eps_p95, alpha=0.25, color='tab:blue',
                       label='5th–95th pct.')
    ax50c.plot(frq_nz, eps_med, 'k', lw=1.5, label='Median')
    ax50c.set_xscale('log')
    ax50c.set_xlim([100, frqMax])
    ax50c.set_ylabel('$\\varepsilon_H^2$ (dB)')
    ax50c.set_xlabel('Frequency (Hz)')
    ax50c.set_title(f'(c) Norm. FRF random error $\\varepsilon_H(\\omega)$, $L = {NbPings}$ impacts')
    ax50c.legend(loc='upper right', fontsize=8)
    ax50c.grid(True, which="major", ls="-", color='0.65')
    ax50c.grid(True, which="minor", ls="-", color='0.85')

    # (d) representative impulse responses at four microphone positions
    Dyn_d = 60
    for i, (k, lbl, nf) in enumerate(zip(demo_mics_idx, mic_pos_labels, noise_floors_dB)):
        ri_dB = 20 * np.log10(np.maximum(np.abs(RI_demo[:, k]) / RI_peak[k], 1e-6))
        ax50d[i].plot(1000 * tW, ri_dB, 'k', lw=0.8)
        ax50d[i].axhline(nf, color='tab:red', lw=1.2, ls='--', label=f'NF {nf:.0f} dB')
        ax50d[i].set_xlim([0, 1000 * tWMax])
        ax50d[i].set_ylim([-Dyn_d, 5])
        ax50d[i].set_xlabel('Time (ms)')
        prefix = '(d) ' if i == 0 else ''
        ax50d[i].set_title(f'{prefix}{lbl} (#{k})', fontsize=9)
        if i == 0:
            ax50d[i].set_ylabel('Level (dB re peak)')
        ax50d[i].legend(fontsize=7, loc='lower right')
        ax50d[i].grid(True, which="major", ls="-", color='0.65')

    fig50.savefig(os.path.join(out_dir, 'Violin_Demo_Summary.png'), dpi=150,
                 bbox_inches='tight')
    plt.close(fig50)

    # --- Figure 60: Causality check ---
    # Load mic geometry and TOAs
    XYZm_mics = np.load(os.path.join(project_dir, 'results/GeoCalib/XYZViolinsAligned.npy'))[:NbMems]
    TOAs = np.load(os.path.join(project_dir, 'results/GeoCalib/MeanHammerImpactToMemsTOAs.npy'))

    # 4 spatially representative mics: top (max z), bottom (min z), back (min y), left (min x)
    ik_top  = int(np.argmax(XYZm_mics[:, 2]))
    ik_bot  = int(np.argmin(XYZm_mics[:, 2]))
    ik_back = int(np.argmin(XYZm_mics[:, 1]))
    ik_left = int(np.argmin(XYZm_mics[:, 0]))
    demo_mics_60  = [ik_top, ik_bot, ik_back, ik_left]
    mic_labels_60 = ['Top', 'Bottom', 'Back', 'Left']

    # (a) IRs normalised to 0 dB at peak
    RI_60 = RIhm[demo_v]                          # (WinLen, NbMems)
    RI_peak_60 = np.max(np.abs(RI_60), axis=0)
    RI_peak_60 = np.where(RI_peak_60 == 0, 1.0, RI_peak_60)

    # (b) Excess-phase norms: phi_exc = phi_actual - phi_min-phase
    H_demo60   = Hhm[demo_v, :, :]                # (Nf, NbMems)

    # SNR per frequency, averaged across mics
    Coh_60     = np.clip(Cohm[demo_v, :, :], 1e-9, 1 - 1e-9)  # (Nf, NbMems)
    SNR_avg_60 = np.mean(Coh_60 / (1 - Coh_60), axis=1)        # (Nf,) linear
    snr_thresh_dB60 = 0.0   # dB — only use frequencies where SNR > 0 dB
    snr_mask_60 = 10 * np.log10(SNR_avg_60) > snr_thresh_dB60  # (Nf,) bool
    # Starting index for unwrapping: frequency of maximum average SNR
    i_peak_snr60 = int(np.argmax(SNR_avg_60))

    # Band-limited minimum phase: zero log-magnitude outside high-SNR band
    # so the Hilbert transform is not corrupted by noisy low/high-freq ends
    log_mag60    = np.log(np.abs(H_demo60) + 1e-12)
    log_mag60_bl = np.where(snr_mask_60[:, np.newaxis], log_mag60, 0.0)
    phi_min60    = -np.imag(sig.hilbert(log_mag60_bl, axis=0))

    # Phase unwrapping starting from the max-SNR frequency (outward in both directions)
    angles_60 = np.angle(H_demo60)                                 # (Nf, NbMems)
    phi_up    = np.unwrap(angles_60[i_peak_snr60:, :], axis=0)    # upward
    phi_dn    = np.unwrap(angles_60[i_peak_snr60::-1, :], axis=0)[::-1, :]  # downward
    phi_act60 = np.concatenate([phi_dn[:-1, :], phi_up], axis=0)  # (Nf, NbMems)

    # Align minimum phase to actual phase at the anchor frequency
    phi_min60 += (phi_act60[i_peak_snr60, :] - phi_min60[i_peak_snr60, :])[np.newaxis, :]

    phi_exc60      = phi_act60 - phi_min60
    # RMS norm restricted to high-SNR frequencies
    phi_exc_norm60 = np.sqrt(np.mean(phi_exc60[snr_mask_60, :] ** 2, axis=0))  # (NbMems,)

    fig60 = plt.figure(figsize=(12, 8))
    gs60 = mgs.GridSpec(2, 4, figure=fig60, height_ratios=[1.5, 1],
                        hspace=0.55, wspace=0.45)
    ax60a = [fig60.add_subplot(gs60[0, i]) for i in range(4)]
    ax60b  = fig60.add_subplot(gs60[1, :])

    Dyn60 = 60
    for i, (k, lbl) in enumerate(zip(demo_mics_60, mic_labels_60)):
        ri_dB = 20 * np.log10(np.maximum(np.abs(RI_60[:, k]) / RI_peak_60[k], 1e-6))
        ax60a[i].plot(1000 * tW, ri_dB, 'k', lw=0.8)
        t_min_ms = 1000 * TOAs[k]
        ax60a[i].axvline(t_min_ms, color='tab:red', lw=1.5, ls='--',
                         label=f'$t_{{\\min}}$ = {t_min_ms:.1f} ms')
        ax60a[i].set_xlim([0, 1000 * tWMax])
        ax60a[i].set_ylim([-Dyn60, 5])
        ax60a[i].set_xlabel('Time (ms)')
        prefix = '(a) ' if i == 0 else ''
        ax60a[i].set_title(f'{prefix}{lbl} (#{k})', fontsize=9)
        if i == 0:
            ax60a[i].set_ylabel('Level (dB re peak)')
        ax60a[i].legend(fontsize=7, loc='upper right')
        ax60a[i].grid(True, which='major', ls='-', color='0.65')

    ax60b.hist(phi_exc_norm60, bins=32, color='steelblue', edgecolor='k', lw=0.5)
    ax60b.set_xlabel(r'$\|\phi_{\mathrm{exc}}\|$ (rad RMS)')
    ax60b.set_ylabel('Count')
    ax60b.set_title(f'(b) Excess-phase norm distribution — {NbMems} channels')
    ax60b.grid(True, which='major', ls='-', color='0.65', alpha=0.6)

    fig60.suptitle(f'Causality check — Violin #{NumViolon[demo_v]}', fontsize=12)
    fig60.savefig(os.path.join(out_dir, 'Violin_Causality_Check.png'), dpi=150,
                  bbox_inches='tight')
    plt.close(fig60)

    print("All figures plotted and saved to results/Figures/ successfully.")

if __name__ == "__main__":
    main()
