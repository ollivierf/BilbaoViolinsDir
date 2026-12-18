#!/usr/bin/env python
# coding: utf-8

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap
_bootstrap.setup(os.path.splitext(os.path.basename(__file__))[0])

# In[1]:


get_ipython().run_line_magic('matplotlib', 'inline')
import numpy as np
import warnings
import matplotlib.pyplot as plt
import scipy.signal as sig
import os
from numpy.fft import rfft, irfft 
import re
import sys, os

warnings.filterwarnings("ignore")
# Add the directory containing the package to sys.path
package_dir = os.path.abspath("../scripts")
if package_dir not in sys.path:
    sys.path.insert(0, package_dir)
import Tools3D as tools3d

#Vitesse du son au moment de la mesure, dependant de la temperature:
Tc = 21.5 
C = np.sqrt( 1.4 * 287 *(Tc + 273) )
Path = './'
DatFiles = [f for f in os.listdir('../data/raw/Marteau') if f.endswith('.dat')]
DatFiles = [DatFiles[i] for i in [0,3,4,5,1,2]]
NbMems = 256
NbVoies = 260
Fe = 50000
WinLen = 10000
iDly = 5
NbPings = 5
NbViol = 6
Dyn = 30
SMemsPaPerDigit = 3.54e-6 # Pa/digit
SMicRefVPerPa= 1e-3 # V/Pa
SHammerVPerN = 22.5e-3# V/N
SAnalogVPerDigit = 0.332e-6# V/digit
FRFMems1 = np.load('../results/FRFMems/FRFMemsHOSMAAvg.npz')['FRF']
fMems1 = np.load('../results/FRFMems/FRFMemsHOSMAAvg.npz')['f']
FRFMems1 += 1 - FRFMems1[np.argmin(np.abs(fMems1-1000))]
FRFMems1 /= SMemsPaPerDigit
frqmin = 100
frqmax = 12500

_=plt.plot(fMems1,FRFMems1,'k')



# ## Arrangement des 5 coups de marteau en 5 observations

# In[2]:


tW = np.arange(WinLen)/Fe
tWMax = 0.02
#RectTuckeyWindow for the hammer signal
lenWHmr = 200
RectTukeyWin = sig.windows.tukey(2*lenWHmr, alpha=0.5)
RectTukeyWin = RectTukeyWin[lenWHmr:]
RectTukeyWin = np.hstack((RectTukeyWin, np.zeros(WinLen-lenWHmr)))
plt.plot(1000*tW, RectTukeyWin)
plt.xlim(0, 1000*tWMax)


# In[3]:


from scipy.signal import butter, filtfilt
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import os
import gc
import tempfile

Process=_bootstrap.recompute()  # notebook had True; see PIPELINE_RECOMPUTE in _bootstrap.py
if Process:

    Thrshld = 0.5
    # Design a Butterworth filter
    cutoffL = frqmin  # Cutoff frequency in Hz
    cutoffH = frqmax  # Cutoff frequency in Hz

    order = 6  # Filter order
    b, a = butter(order, np.array([cutoffL, cutoffH]) / (0.5 * Fe), btype='Bandpass')

    FramesHmr = []
    FramesMcr = []
    FramesMms = []
    nv = -1 
    NumViolon = []  
    print(DatFiles)

    # Configure processing threads explicitly according to MESU / SLURM documentation allocations
    if 'SLURM_CPUS_PER_TASK' in os.environ:
        max_threads = int(os.environ['SLURM_CPUS_PER_TASK'])
    elif 'SLURM_JOB_CPUS_PER_NODE' in os.environ:
        max_threads = int(os.environ['SLURM_JOB_CPUS_PER_NODE'])
    else:
        # Fallback for local PC / interactive nodes without explicit slurm allocation
        max_threads = min(8, os.cpu_count() or 1)

    # Cap max threads and prevent nested multithreading (e.g. OpenBLAS/MKL) from exploding the thread count
    max_threads = min(16, max_threads)
    os.environ['OMP_NUM_THREADS'] = "1"
    os.environ['MKL_NUM_THREADS'] = "1"
    os.environ['NUMEXPR_NUM_THREADS'] = "1"
    os.environ['OPENBLAS_NUM_THREADS'] = "1"

    print(f"Configured ThreadPoolExecutor with {max_threads} workers based on environment allocations.")

    for f in tqdm(DatFiles):
        NumViolon.append(int(re.findall(r'\d+', f)[0]))
        nv += 1

        # Use memmap to avoid loading the entire 376MB file blocks into memory instantly
        data = np.memmap('../data/raw/Marteau/' + f, dtype='int32', mode='r').reshape((-1, NbVoies))

        NbEch = data.shape[0]
        # Compensate for average Mems FRF
        # Rmq : Les DatFiles n'ont pas tous la même longueur, donc on interpole le FRF pour chaque fichier
        Freqs = np.fft.rfftfreq(NbEch, 1/Fe)
        FRFInt = np.interp(Freqs, fMems1, np.real(FRFMems1)) + 1j * np.interp(Freqs, fMems1, np.imag(FRFMems1))

        # Use a secondary disk-backed memmap for Mems instead of loading the array in RAM
        temp_mems_file = os.path.join(tempfile.gettempdir(), f'temp_mems_proc_{nv}.dat')
        Mems = np.memmap(temp_mems_file, dtype=np.float32, mode='w+', shape=(NbEch, NbMems))

        # Parallel computation for extraction, casting, FRF compensation and filtering
        def process_channel(k):
            # Because data is a memmap, this cleanly loads just this single column from disk into memory
            col = data[:, k+1].astype(np.float32)
            col = np.fft.irfft(np.fft.rfft(col) / FRFInt, n=NbEch)
            return filtfilt(b, a, col)

        with ThreadPoolExecutor(max_workers=max_threads) as executor:
            # Lazy iteration limits memory spikes
            for k, res in enumerate(executor.map(process_channel, range(NbMems))):
                Mems[:, k] = res

        # Make sure Mems is fully coherent on disk
        Mems.flush()

        Refs = np.array(data[:, NbMems+1:]).astype('float')*SAnalogVPerDigit
        t = np.arange(NbEch)/Fe

        # Flush the read memmap from memory to prevent progressive accumulation side-effects
        del data
        gc.collect()

        Hammer = Refs[:,2]/SHammerVPerN # Newton
        # Filtrage passe-bande [100, 12.5k
        # ] Hz
        Hammer = filtfilt(b,a,Hammer)
        Micref = Refs[:,1]/SMicRefVPerPa
        Micref = filtfilt(b,a,Micref)    

        for i in range(NbPings):
            Ham = Hammer/np.max(np.abs(Hammer))
            for j in range(len(Hammer)):
                if Ham[j] > Thrshld:
                    iTrig = j - iDly
                    j += WinLen - iDly
                    Hmr = Hammer[iTrig:iTrig+WinLen] * RectTukeyWin            
                    Mcr = Micref[iTrig:iTrig+WinLen]

                    # Force copy to array so we can drop the memmap fully afterward
                    Mms = np.array(Mems[iTrig:iTrig+WinLen, :])  

                    Hmr[200:] = 0
                    inegs = np.where(Hmr[:200] < 0)
                    Hmr[:200] -= np.mean(Hmr[inegs]) 
                    HmrN = Hmr/np.max(np.abs(Hmr))
                    McrN = Mcr/np.max(np.abs(Mcr))
                    MmsN = Mms/np.max(np.abs(Mms), axis=0)[None,:]

                    FramesHmr.append(Hmr)
                    FramesMcr.append(Mcr)
                    FramesMms.append(Mms)
                    break     
        Hammer = Hammer[j:]
        Micref = Micref[j:] 
        Mems = Mems[j:,:]    

        # Free Mems memmap view references cleanly and delete the tmp file
        del Mems
        gc.collect()
        try:
            os.remove(temp_mems_file)
        except OSError:
            pass

    # Reshape the arrays as requested
    FramesHmr = np.array(FramesHmr).reshape((NbViol, NbPings, WinLen, 1))
    FramesMcr = np.array(FramesMcr).reshape((NbViol, NbPings, WinLen, 1))
    FramesMms = np.array(FramesMms).reshape((NbViol, NbPings, WinLen, NbMems))


# In[4]:


fig,ax = plt.subplots(NbViol,1,figsize=(10,10)) 
for nv in range(NbViol):
    # Create secondary axis for envelopes
    ax2 = ax[nv].twinx()
    ax[nv].plot(1000*tW,FramesHmr[nv, :, :, 0].T,'k', lw = 0.5)
    ax[nv].plot(1000*tW,10*RectTukeyWin,'r', lw = 0.5)
    ax2.plot(1000*tW, FramesMms[nv, :, :, 0].T,'darkgrey', lw = 0.5)
    ax[nv].set_xlim([0, 1000*tWMax])
    ax[nv].text(1000*tWMax, 10, f'Violin #{NumViolon[nv]:d}   ', fontsize=12, ha='right')
    ax[nv].set_ylim([-20, 20])
    ax[nv].set_ylabel('Force (N)')
    ax2.set_ylim([-2.5, 2.5])
    ax2.set_ylabel('Ac. pressure (Pa)', color='darkgrey')

    # Add grid
    ax[nv].grid(True, linestyle=':', alpha=0.6)

    # Remove tick labels
    if nv < NbViol - 1:
        ax[nv].set_xticklabels([])
    else:    
        ax[nv].set_xlabel('Time (ms)')

    # Keep axis and ticks
    ax[nv].xaxis.set_ticks_position('bottom')
    ax[nv].yaxis.set_ticks_position('left')
    ax2.yaxis.set_ticks_position('right')

    # Set colors for clarity
    ax2.tick_params(axis='y', labelcolor='darkgrey')
fig.tight_layout()


# # Systeme Linéaire Marteau-Micro de l'antenne
# ## Calcul des cohérences, fonctions de transfert et RIs

# In[5]:


Process=_bootstrap.recompute()  # notebook had True; see PIPELINE_RECOMPUTE in _bootstrap.py
if Process:
    import gc
    import os

    n_viol = FramesMms.shape[0]
    n_freq = WinLen // 2 + 1
    n_mems = FramesMms.shape[3]

    # Pre-allocate output arrays to avoid huge memory spikes when computing FFT over the full array
    Shh = np.zeros((n_viol, n_freq, 1), dtype=np.float32)
    Srr = np.zeros((n_viol, n_freq, 1), dtype=np.float32)
    Smm = np.zeros((n_viol, n_freq, n_mems), dtype=np.float32)
    Shr = np.zeros((n_viol, n_freq, 1), dtype=np.complex64)
    Shm = np.zeros((n_viol, n_freq, n_mems), dtype=np.complex64)
    Srm = np.zeros((n_viol, n_freq, n_mems), dtype=np.complex64)

    for v in range(n_viol):
        # Process one violin sequentially (axis=1 becomes time dimension within a ping subset)
        hmr_f = rfft(FramesHmr[v], axis=1).astype(np.complex64)
        mcr_f = rfft(FramesMcr[v], axis=1).astype(np.complex64)
        mms_f = rfft(FramesMms[v], axis=1).astype(np.complex64)

        Shh[v] = np.mean(np.abs(hmr_f)**2, axis=0)
        Srr[v] = np.mean(np.abs(mcr_f)**2, axis=0)
        Smm[v] = np.mean(np.abs(mms_f)**2, axis=0)

        Shr[v] = np.mean(np.conj(hmr_f) * mcr_f, axis=0)
        Shm[v] = np.mean(np.conj(hmr_f) * mms_f, axis=0)
        Srm[v] = np.mean(np.conj(mcr_f) * mms_f, axis=0)

        del hmr_f, mcr_f, mms_f
        gc.collect()

    # Cohérences
    Cohr = np.abs(Shr)**2 / (Shh * Srr)
    Cohm = np.abs(Shm)**2 / (Shh * Smm)
    Corm = np.abs(Srm)**2 / (Srr * Smm)

    # FRFs
    Hhr = Shr / Shh 
    Hhm = Shm / Shh
    Hrm = Srm / Srr

    # Pre-allocate RIs
    RIhr = np.zeros((n_viol, WinLen, 1), dtype=np.float32)
    RIhm = np.zeros((n_viol, WinLen, n_mems), dtype=np.float32)
    RIrm = np.zeros((n_viol, WinLen, n_mems), dtype=np.float32)

    for v in range(n_viol):
        RIhr[v] = irfft(Hhr[v], axis=0, n=WinLen).astype(np.float32)
        RIhm[v] = irfft(Hhm[v], axis=0, n=WinLen).astype(np.float32)
        RIrm[v] = irfft(Hrm[v], axis=0, n=WinLen).astype(np.float32)
        gc.collect()

    frq = np.fft.rfftfreq(WinLen, 1/Fe)
    np.savez('./../results/ViolinsFRFsAndRIs.npz', frq=frq, Shh=Shh, Srr=Srr, Smm=Smm, Shr=Shr, Shm=Shm, Srm=Srm, Cohr=Cohr, Cohm=Cohm, Corm=Corm, Hhr=Hhr, Hhm=Hhm, Hrm=Hrm, RIhr=RIhr, RIhm=RIhm, RIrm=RIrm)
else:
    data = np.load('../results/ViolinsFRFsAndRIs.npz')
    frq = data['frq']
    Shh = data['Shh']
    Srr = data['Srr']
    Smm = data['Smm']
    Shr = data['Shr']
    Shm = data['Shm']
    Srm = data['Srm']
    Cohr = data['Cohr']
    Cohm = data['Cohm']
    Corm = data['Corm']
    Hhr = data['Hhr']
    Hhm = data['Hhm']
    Hrm = data['Hrm']
    RIhr = data['RIhr']
    RIhm = data['RIhm']
    RIrm = data['RIrm']


# In[6]:


frqMax = 10000
tWMax = 0.02
Dyn = 50
# Find the indices of the maximum value in Hhm (Global Max)
iViol, iFreq, nm_maxLvl = np.unravel_index(np.argmax(np.abs(Hhm)), Hhm.shape)
print(f"Max Level of Hhm detected for Violin #{NumViolon[iViol]} at {frq[iFreq]:.1f} Hz on Mems #{nm_maxLvl}")
nm_1m = 15
Cohmin = np.min(Cohm[:,:,::16],axis=2)
Cohmax = np.max(Cohm[:,:,::16],axis=2)
CohAvg = np.mean(Cohm[:,:,::16],axis=2)

FRFmin = np.min(np.abs(Hhm[:,:,::25]),axis=2)
FRFmax = np.max(np.abs(Hhm[:,:,::25]),axis=2)
FRFAvg = np.mean(np.abs(Hhm[:,:,::25]),axis=2)
fig30, ax30 = plt.subplots(6,1,figsize=(8,8))
fig31, ax31 = plt.subplots(6,1,figsize=(8,8))
fig32, ax32 = plt.subplots(6,1,figsize=(8,8))
fig33, ax33 = plt.subplots(6,1,figsize=(8,8))

VGlobalMax = np.abs(Hhm[iViol, iFreq, nm_1m])
VGlobalMaxdB = 20*np.log10(VGlobalMax)

for nv in range(NbViol):
    #Cohérence

    # extent = [x_min, x_max, y_min, y_max]
    extent = [frq[0], frq[-1], 0, NbMems]
    # We transpose (.T) Cohm so that Frequency corresponds to X-axis (columns) and Mems to Y-axis (rows)
    ax30[nv].imshow(100*Cohm[nv,:,:].T, extent=extent,
                    aspect='auto', origin='lower', cmap='Greys_r', interpolation='none')

    ax30[nv].set_xscale('log')
    ax30[nv].set_xlim([100, frqMax])
    ax30[nv].set_ylabel('Mems Index')
    ax30[nv].xaxis.set_ticks_position('bottom')
    ax30[nv].yaxis.set_ticks_position('left')
    ax30[nv].grid(True, which="major", ls="-", color='0.65')
    ax30[nv].grid(True, which="minor", ls="-", color='0.35', alpha=0.5)    


    # ax31[nv].plot(frq, 100*Cohm[nv,:,nm_1m], 'k', lw = 2)
    ax31[nv].plot(frq, 100*np.mean(Cohm[nv,:,:],axis = 1), 'k', lw = 2)

    ax31[nv].set_xscale('log')
    ax31[nv].set_xlim([100, frqMax])
    ax31[nv].set_ylabel('%')
    ax31[nv].xaxis.set_ticks_position('bottom')
    ax31[nv].yaxis.set_ticks_position('left')
    ax31[nv].grid(True, which="major", ls="-", color='0.65')
    ax31[nv].grid(True, which="minor", ls="-", color='0.35', alpha=0.5)    

    # Remove tick labels
    if nv < 5:
        ax31[nv].set_xticklabels([])
    else:    
        ax31[nv].set_xlabel('Frequency (Hz)')
    if not nv : 
        #ax31[nv].set_title(f'Coherence Mems#{nm_1m}/Ham')
        ax31[nv].set_title(f'Average Coherence Mems/Hammer')
    #FRF Amplitude
    ax32[nv].plot(frq, 20*np.log10(np.abs(Hhm[nv,:,nm_1m])), 'k', lw = 2, zorder = 2)
    ax32[nv].set_xscale('log')
    ax32[nv].set_xlim([100, frqMax])
    ax32[nv].set_ylim([VGlobalMaxdB-Dyn, VGlobalMaxdB+5])
    ax32[nv].set_ylabel('Magnitude (dB)')
    ax32[nv].xaxis.set_ticks_position('bottom')
    ax32[nv].yaxis.set_ticks_position('left')
    ax32[nv].grid(True, which="major", ls="-", color='0.65')
    ax32[nv].grid(True, which="minor", ls="-", color='0.35', alpha=0.5)    

    #FRF Phase
    # ax3b = ax32[nv].twinx()
    # ax3b.plot(frq, np.unwrap(np.angle(Hhm[nv,:,nm_1m])),'r', '-', lw = 2, zorder = 1 )  
    # ax3b.set_ylabel('radians')
    # ax3b.xaxis.set_ticks_position('bottom')
    # ax3b.yaxis.set_ticks_position('right')
    if nv < 5:
        ax32[nv].set_xticklabels([])
    else:    
        ax32[nv].set_xlabel('Frequency (Hz)')
    if not nv : 
        ax32[nv].set_title(f'FRF Mems#{nm_1m}/Ham')

    Gain = 1/np.max(np.abs(RIhm),axis = 1)[:,None,:]
    FramesMmsN = FramesMms/np.max(np.abs(FramesMms), axis=2)[:,:,None]
    RIhmN = RIhm*Gain
    Gain /= np.max(np.abs(Gain), axis=0) # Normalize Gain

    ax33[nv].plot(1000*(tW-iDly/Fe), FramesMmsN[nv,:,:,nm_1m].T, 'r', lw = 0.2)
    ax33[nv].plot(1000*tW, RIhmN[nv, :, nm_1m], 'k', lw = 2)    

    ax33[nv].set_xlim([0, 1000*tWMax])
    ax33[nv].set_ylabel('Pression (Pa/N)')
    ax33[nv].text(1000*tWMax, 0.5, f'Violin #{NumViolon[nv]:d}   ', fontsize=12, ha='right')
    ax33[nv].grid(True, which="major", ls="-", color='0.65')
    ax33[nv].grid(True, which="minor", ls="-", color='0.35', alpha=0.5)    

    ax33[nv].xaxis.set_ticks_position('bottom')
    ax33[nv].yaxis.set_ticks_position('left')
    # Remove tick labels
    if nv < 5:
        ax33[nv].set_xticklabels([])
    else:    
        ax33[nv].set_xlabel('Time (ms)')
    if not nv : 
        ax33[nv].set_title(f'Normalized Impulse Response Mems#{nm_1m}/Ham')
fig30.tight_layout()
fig31.tight_layout()
fig32.tight_layout()
fig33.tight_layout()    


# In[7]:


from mpl_toolkits.axes_grid1 import make_axes_locatable

fig40, [ax40, ax41] = plt.subplots(2, 1, figsize=(8, 4))

# Skip DC bin (frq[0]=0) to avoid log(0) issues
frq_nz = frq[1:]
CohAvg2D = np.mean(Cohm, axis=0)[1:, :]  # shape: (nFreq-1, NbMems)

X, Y = np.meshgrid(frq_nz, np.arange(NbMems))
mapbl = ax40.pcolormesh(X, Y, 100*CohAvg2D.T, vmin=0, vmax=100, cmap='Greys_r', shading='auto')

ax40.set_xscale('log')
ax40.set_xlim([100, frqMax])
ax40.set_ylabel('Mems Index')
ax40.yaxis.set_ticks_position('left')
ax40.grid(True, which="major", ls="-", color='0.65')
ax40.grid(True, which="minor", ls="-", color='0.35', alpha=0.5)
plt.setp(ax40.get_xticklabels(), visible=False)

# Add colorbar via make_axes_locatable to avoid shrinking ax40 relative to ax41
divider40 = make_axes_locatable(ax40)
cax = divider40.append_axes("right", size="5%", pad=0.05)
fig40.colorbar(mapbl, cax=cax)

ax41.plot(frq_nz, 100*np.mean(Cohm, axis=(0,2))[1:], 'k', lw=2)
ax41.set_xscale('log')
ax41.set_xlim([100, frqMax])
ax41.set_ylim([0, 105])
ax41.set_ylabel('%')
ax41.xaxis.set_ticks_position('bottom')
ax41.yaxis.set_ticks_position('left')
ax41.grid(True, which="major", ls="-", color='0.65')
ax41.grid(True, which="minor", ls="-", color='0.35', alpha=0.5)

# Add matching invisible spacer to ax41 so widths stay aligned
divider41 = make_axes_locatable(ax41)
cax41 = divider41.append_axes("right", size="5%", pad=0.05)
cax41.axis('off')

ax41.set_xlabel('Frequency (Hz)')
ax40.set_title('Total Average Coherence Mems/Hammer')
fig40.tight_layout()
plt.show()

