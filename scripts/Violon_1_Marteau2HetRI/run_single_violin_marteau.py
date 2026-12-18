import argparse
import numpy as np
import scipy.signal as sig
import os, sys, re
from numpy.fft import rfft, irfft
from scipy.signal import butter, filtfilt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--violin', type=int, required=True, help='Index of the violin in the DatFiles list (0-5)')
    parser.add_argument('--project_dir', type=str, required=True)
    args = parser.parse_args()

    v_idx = args.violin
    project_dir = args.project_dir

    # Constants from the notebook
    Fe = 50000
    WinLen = 10000
    iDly = 5
    NbPings = 5
    NbMems = 256
    NbVoies = 260
    SMemsPaPerDigit = 3.54e-6
    SMicRefVPerPa= 1e-3
    SHammerVPerN = 22.5e-3
    SAnalogVPerDigit = 0.332e-6
    Thrshld = 0.5
    
    # Files
    dat_dir = os.path.join(project_dir, 'data/raw/Marteau')
    DatFiles = [f for f in os.listdir(dat_dir) if f.endswith('.dat')]
    DatFiles = [DatFiles[i] for i in [0,3,4,5,1,2]]
    
    if v_idx < 0 or v_idx >= len(DatFiles):
        print(f"Invalid violin index: {v_idx}")
        sys.exit(1)
        
    f_name = DatFiles[v_idx]
    num_violon = int(re.findall(r'\d+', f_name)[0])
    print(f"Processing Array Index {v_idx}, File: {f_name} (Violin #{num_violon})")

    # Mems FRF Calibration
    frf_mems_file = os.path.join(project_dir, 'results/FRFMems/FRFMemsHOSMAAvg.npz')
    FRFMems1 = np.load(frf_mems_file)['FRF']
    fMems1 = np.load(frf_mems_file)['f']
    FRFMems1 += 1 - FRFMems1[np.argmin(np.abs(fMems1-1000))]
    FRFMems1 /= SMemsPaPerDigit

    # Tuckey Window
    lenWHmr = 200
    RectTukeyWin = sig.windows.tukey(2*lenWHmr, alpha=0.5)[lenWHmr:]
    RectTukeyWin = np.hstack((RectTukeyWin, np.zeros(WinLen-lenWHmr)))

    # Butter filter
    cutoffL, cutoffH = 100, 10000
    b, a = butter(6, np.array([cutoffL, cutoffH]) / (0.5 * Fe), btype='Bandpass')

    # Process one file
    FramesHmr, FramesMcr, FramesMms = [], [], []

    filepath = os.path.join(dat_dir, f_name)
    with open(filepath) as DatFile:
        data = np.fromfile(DatFile, dtype='int32').reshape((-1, NbVoies))
        Mems = data[:, 1:NbMems+1].astype('float')
        
        Freqs = np.fft.rfftfreq(Mems.shape[0], 1/Fe)
        FRFInt = np.interp(Freqs, fMems1, np.real(FRFMems1)) + 1j * np.interp(Freqs, fMems1, np.imag(FRFMems1))
        Mems = np.fft.irfft(np.fft.rfft(Mems, axis=0) / FRFInt[:,None], axis=0)
        
        Refs = data[:, NbMems+1:].astype('float')*SAnalogVPerDigit
        NbEch = data.shape[0]

    Hammer = Refs[:,2]/SHammerVPerN
    Hammer = filtfilt(b, a, Hammer)
    Micref = Refs[:,1]/SMicRefVPerPa
    Micref = filtfilt(b, a, Micref)    
    Mems = filtfilt(b, a, Mems, axis=0)
        
    for i in range(NbPings):
        Ham = Hammer/np.max(np.abs(Hammer))
        for j in range(len(Hammer)):
            if Ham[j] > Thrshld:
                iTrig = j - iDly
                j += WinLen - iDly
                Hmr = Hammer[iTrig:iTrig+WinLen] * RectTukeyWin            
                Mcr = Micref[iTrig:iTrig+WinLen]
                Mms = Mems[iTrig:iTrig+WinLen, :]  
                
                Hmr[200:] = 0
                inegs = np.where(Hmr[:200] < 0)
                Hmr[:200] -= np.mean(Hmr[inegs]) 
                
                FramesHmr.append(Hmr)
                FramesMcr.append(Mcr)
                FramesMms.append(Mms)
                break     
        Hammer = Hammer[j:]
        Micref = Micref[j:] 
        Mems = Mems[j:,:]    

    FramesHmr = np.array(FramesHmr).reshape((NbPings, WinLen, 1))
    FramesMcr = np.array(FramesMcr).reshape((NbPings, WinLen, 1))
    FramesMms = np.array(FramesMms).reshape((NbPings, WinLen, NbMems))
    
    # Calculate DSPs/CSPs over the pings (axis=0 for the pings dimension now)
    # The original notebook did np.mean(..., axis=1) where axis 0=Violon, 1=Ping, 2=Time/Freq
    # Here axis 0=Ping, 1=Time/Freq
    Shh = np.mean(np.abs(rfft(FramesHmr, axis=1))**2, axis=0)
    Srr = np.mean(np.abs(rfft(FramesMcr, axis=1))**2, axis=0)
    Smm = np.mean(np.abs(rfft(FramesMms, axis=1))**2, axis=0)
    
    Shr = np.mean(np.conj(rfft(FramesHmr, axis=1)) * rfft(FramesMcr, axis=1), axis=0)
    Shm = np.mean(np.conj(rfft(FramesHmr, axis=1)) * rfft(FramesMms, axis=1), axis=0)
    Srm = np.mean(np.conj(rfft(FramesMcr, axis=1)) * rfft(FramesMms, axis=1), axis=0)
    
    Cohr = np.abs(Shr)**2 / (Shh * Srr)
    Cohm = np.abs(Shm)**2 / (Shh * Smm)
    Corm = np.abs(Srm)**2 / (Srr * Smm)
    
    Hhr = Shr / Shh 
    Hhm = Shm / Shh
    Hrm = Srm / Srr
    
    RIhr = irfft(Hhr, axis=0)
    RIhm = irfft(Hhm, axis=0)
    RIrm = irfft(Hrm, axis=0)

    # Save intermediate results
    out_dir = os.path.join(project_dir, 'results/tmp_marteau2hetri')
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, f'Violin_{v_idx}.npz'), 
            NumViolon=num_violon,
            FramesHmr=FramesHmr, FramesMcr=FramesMcr, FramesMms=FramesMms,
            Shh=Shh, Srr=Srr, Smm=Smm, Shr=Shr, Shm=Shm, Srm=Srm, 
            Cohr=Cohr, Cohm=Cohm, Corm=Corm, Hhr=Hhr, Hhm=Hhm, Hrm=Hrm, 
            RIhr=RIhr, RIhm=RIhm, RIrm=RIrm)
    
    # Save the DatFiles order just so the merger knows the exact mapping
    np.save(os.path.join(out_dir, 'DatFiles_order.npy'), DatFiles)
    
    print(f"Violin {v_idx} done.")

if __name__ == "__main__":
    main()
