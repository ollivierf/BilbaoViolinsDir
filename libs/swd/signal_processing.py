#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================================
# Created By  : Matthieu Hartenstein
# Created Date: Tue 17th January 2023
# =============================================================================

"""
Useful functions for time and frequency signal processing
"""

# =============================================================================
# Imports
# =============================================================================

import numpy as np
import scipy.signal as scsig
import h5py as h5
import math

# =============================================================================
# Useful functions
# =============================================================================

# Import data (read dat et geocalib toujours nécessaire ?)

def ReadDat(datname, Narray = 256, Nanalog = 2) : 
    """
    Retrieve signals from HDF5 file
    filename: name of the HDF5 file to read
    indMEMS: indices of activated MEMS (should be given by Mµ metadata)
    indAnalog: indices of activated analog channels (should be given by Mµ metadata)
    N_DAC: delay between MEMS and Analog to be compensated (number of samples)
    """
    data = np.fromfile(datname, dtype='int32')
    # print(data.shape)
    Sigs = np.reshape(data,(-1, Narray + Nanalog + 1)).T #V
    # print(Sigs.shape)
    # Ntime = Sigs.shape[1]
    count = Sigs[0,:]
    Mems = Sigs[1:Narray+1,:]
    # Ref =  Sigs[ind_ref,:][np.newaxis,:]
    # Ref =  Sigs[-Nanalog:,:].reshape(Nanalog,Ntime)
    Ref =  Sigs[Narray+1:,:]

    return count, Mems, Ref

def ReadDat1024(file_name, Narray = 1024, analog_channels = [-1], Fs = 50e3):
    data_file = np.fromfile(file_name, dtype='int32')
    Nanalog = len(analog_channels)
    Nchannel_sensors = Narray + Nanalog
    Sigs = np.reshape(data_file,(-1, Nchannel_sensors + 1)).T #V
    time_vect = Sigs[0,:]/Fs
    SensorSigs = Sigs[1:,:]
    Ref = SensorSigs[analog_channels,:]
    mask_Mems = np.ones(Narray + Nanalog, dtype = bool)
    mask_Mems[analog_channels] = False
    Mems = SensorSigs[mask_Mems,:]
    return time_vect, Mems, Ref

def ReadGeoCalib(datafile):
    data = np.load(datafile)
    # arraypos = data['Xm']
    # Memsoff = data['memsoff']
    arraypos = data
    # if Memsoff.shape == 0:
    #     print('All the Mems are working fine.')
    # else:
    #     Warning('%d Mems are not working.'%len(Memsoff))
    return arraypos #, Memsoff


def Readh5(filename, indMems, indAnalog=0, N_DAC=8):
    """
    Retrieve signals from HDF5 file
    filename: name of the HDF5 file to read
    indMEMS: indices of activated MEMS (should be given by Mµ metadata)
    indAnalog: indices of activated analog channels (should be given by Mµ metadata)
    N_DAC: delay between MEMS and Analog to be compensated (number of samples)
    """
    with h5.File(filename, 'r') as h5fid:
        fs = h5fid.attrs['fs']
        nsamples = h5fid.attrs['nsamples']
        
        if isinstance(indMems, int):
            indMEMS = [indMems,]
        if isinstance(indAnalog, int):
            indAnalog = [indAnalog,]

        # Pre-allocation of correct memory storage 
        # accounting for N_DAC to compensate for delays
        sig_analog = np.zeros((nsamples+N_DAC, len(indAnalog)))
        sig_mems = np.zeros((nsamples+N_DAC, len(indMems)))
        # Filling from HDF5 data (up to N_dac for analogue channels)
        sig_analog[:-N_DAC, :] = h5fid['analog'][:, indAnalog]
        # from N_DAC for Mems
        sig_mems[N_DAC:, :] = h5fid['mems'][:, indMems]
    return fs, sig_mems, sig_analog


# resample

def resample_around_peak(timevect, sig, zoom_extent = 0.5/343, Noversampling = 10, eta = .5):
    """
    Resample a signal around its first significant peak, i.e. the first peak larger than a
    fraction eta of the signal's maximum absolute value.
    (see Fig. 2.2 from Matthieu Hartenstein's PhD thesis)
    Inputs : 
    - timevect : array, time vector associated to the signal.
    - sig : array, the signal.
    - zoom_extent : float, temporal extent of the window where the signal is resampled. 
    Default : equivalent duration of a propagation of 50cm. 
    - Noversampling : integer, oversampling ratio. 
    Default : 10
    - eta : float, fraction of the maximum absolute value above which the first peak is sought for.
    Default : 0.5
    Outputs : 
    - timevect_zoom : array, time vector associated to the resampled signal.
    - sig_zoom : array, resampled signal.
    """
    abs_sig = np.abs(sig)
    sig_max = np.nanmax(abs_sig) 
    # search for peaks higher than a fraction eta of the max absolute value
    ipeaks_Mems, _ = scsig.find_peaks(abs_sig, height = eta*sig_max)
    # select index that corresponds to the first peak
    icenter = ipeaks_Mems[0]
    # resample the signal around the selected peak, with a certain temporal extent
    idx_t = np.abs(timevect - timevect[icenter]) < zoom_extent
    buffer = sig[idx_t]
    sig_zoom, timevect_zoom = scsig.resample(buffer, Noversampling*buffer.shape[0], timevect[idx_t])
    return timevect_zoom, sig_zoom

# TOA estimation

def estimate_toa(sig, timevect, eta = .5):
    """
    Find the first significant peak of a signal, i.e. the first peak larger than a
    fraction eta of the signal's maximum absolute value.
    (see Fig. 2.2 from Matthieu Hartenstein's PhD thesis)
    Inputs : 
    - sig : array, the signal.
    - timevect : array, time vector associated to the signal.
    - eta : float, fraction of the maximum absolute value above which the first peak is sought for.
    Default : 0.5
    Outputs : 
    - toa_estimate : float,  time of arrival estimate 
    """
    abs_sig = np.abs(sig)
    sig_max = np.nanmax(abs_sig) 
    ipeaks_Mems, _ = scsig.find_peaks(abs_sig, height = eta*sig_max)
    indpeak_Mems = ipeaks_Mems[0]
    toa_estimate = timevect[indpeak_Mems]
    return toa_estimate

# Frequency band averaging
    
def frequency_band_avg(freqvect, spect, fc_min = 100, fc_max = 1e4, n_bandwidth = 1, base = 2):
    '''
    Performs frequency averaging
    Inputs : 
    - freqvect : (Nfreq,) array of frequencies
    - spect : (Nspec, Nfreq) array, complex spectra,
    - fc_min : float, central frequency of the lowest band,
    - fc_max : float, central frequency of the highest band,
    - n_bandwidth : int, fraction of octave band needed
    Outputs :
    - freqbands : (Nfreq,) array of central frequencies,
    - spect_bands : (Nspec, Nfreq) array of L2 average in each band.
    '''

    # Compute central frequencies
    freq_ratio = base**(1/(2*n_bandwidth)) # ratio between a band's upper and lower freq
    Nbands = int(n_bandwidth*np.log2(fc_max*freq_ratio**2/fc_min))
    freqbands = fc_min*freq_ratio**(2*np.arange(Nbands))

    # Compute frequency band averaged spectrum
    Nspec = spect.shape[0]
    spect_bands = np.zeros((Nspec, Nbands))
    for ind_band in range(Nbands):
        fc_band = freqbands[ind_band] # band central frequency
        fl_band = fc_band/freq_ratio # band lower freq
        fu_band = fc_band*freq_ratio # band higher freq
        inds_band = np.logical_and(freqvect>fl_band/freq_ratio, freqvect<fu_band*freq_ratio)
        spect_bands[:, ind_band] = np.sqrt(np.mean(np.abs(spect[:, inds_band])**2, axis = 1))

    return freqbands, spect_bands


# Compute window

def comp_cosine_window(N_time, N_fading, fade_in = True, fade_out = True):
    '''
    Computes a cosine window.
    Inputs : 
    - N_sig : int, length of the signal,
    - N_window : int, length of the fading (in number of samples),
    - fade_in : bool, if True, applies fade in,
    - fade_out : bool, if True, applies fade out
    Outputs :
    - window : array, the cosine window
    '''
    fading_vect = (1 - np.cos(np.pi*np.arange(N_fading)/N_fading))/2
    window = np.ones(N_time)
    if fade_in:
        window[:N_fading] = fading_vect
    if fade_out:
        window[-N_fading:] = np.flip(fading_vect)
    return window



# next power of 2
def nextpow2(x):
    '''
    Returns the next power of 2 of a float x
    '''
    return 2**math.ceil(np.log2(x))

## Functions useful for frequency analysis
def compute_csd_welch(x, y, Fs = 50e3, Nperseg = 2**14, Noverlap = int(0.8*2**14), Nfft = 2**14, window = 'hann'):
    '''
    Cross-spectra estimation using Welch periodograms.
    Inputs : 
    - x : array, input signal.
    - y : array, output signal,
    - Fs : float, sampling frequency.
    - Nperseg : int, number of samples per frame. Default : 2^14.
    - Noverlap : int, number of overlapping samples between two frames. Default : 0.8*2^14.
    - Nfft : int, number of points for the FFT. Default : 2^14.
    - window : string, type of window used for the FFT. Default : 'hann'.
    Outputs : 
    - freqvect : array, frequencies.
    - Sxy : array, cross-spectrum.
    '''
    freqvect, Sxy = scsig.csd(x, y, 
                fs=Fs, window=window, 
                nperseg= Nperseg, noverlap = Noverlap, 
                nfft=Nfft)
    return freqvect, Sxy


def compute_TF_welch(x,y,Fs, Nperseg = 2**14, Noverlap = int(0.8*2**14), Nfft = 2**14, window = 'hann'):
    '''
    Transfer function estimation based on cross and auto-spectra computed using Welch periodograms.
    Inputs : 
    - x : array, input signal.
    - y : array, output signal,
    - Fs : float, sampling frequency.
    - Nperseg : int, number of samples per frame. Default : 2^14.
    - Noverlap : int, number of overlapping samples between two frames. Default : 0.8*2^14.
    - Nfft : int, number of points for the FFT. Default : 2^14.
    - window : string, type of window used for the FFT. Default : 'hann'.
    Outputs : 
    - freqvect : array, frequencies.
    - H1 : array, 'H1' estimate of the transfer function.
    - Cxy : array, coherence function.
    '''
    freqvect, Sxy = compute_csd_welch(x,y, Fs, Nperseg = Nperseg, Noverlap = Noverlap, Nfft = Nfft, window = window)
    _, Sxx = compute_csd_welch(x,x, Fs = Fs, Nperseg = Nperseg, Noverlap = Noverlap, Nfft = Nfft, window = window)
    _, Syy = compute_csd_welch(y,y, Fs, Nperseg = Nperseg, Noverlap = Noverlap, Nfft = Nfft, window = window)
    H1 = Sxy/Sxx
    H2 = Syy/np.conjugate(Sxy)
    H3 = 0
    Cxy = H1/H2
    return freqvect, H1, Cxy


#%% Inverse filtering

def compute_inverse_filter(x, Nfft, Fs):
    '''
    Computes the inverse filter corresponding to an input signal x.
    Inputs :
    - x : array, input signal.
    - Nfft : int, number of frequency points for the inverse filter.
    - Fs : float, sampling frequency.
    Outputs : 
    - X_tilde : array, inverse filter in the frequency domain.
    '''
    X = np.fft.rfft(x, Nfft)/Fs
    epsilon = 1e-2*np.mean(np.abs(X))
    X_tilde = (X.conj()/(X*X.conj()+ epsilon))[np.newaxis,:]
    return X_tilde

def compute_inverse_filter_Novak(f1, f2, duration, freqvect):
    '''
    Computes the analytical inverse filter corresponding to a Synschronized Swept Signal (Novak, JAES, 2015)
    Inputs :
    - f1 : float, starting frequency of the SSS.
    - f2 : float, final frequency of the SSS.
    - duration : float, approximate duration of the SSS.
    - freqvect : array, frequencies corresponding to the analysis.
    Outputs : 
    - X_tilde : array, inverse filter in the frequency domain.
    '''
    L = round(f1/np.log(f2/f1)*duration)/f1
    X_tilde = 2*np.sqrt(freqvect/L)*np.exp( \
        -2*1j*np.pi * freqvect* L \
        *(1 - np.log(freqvect/ f1)) \
        + 1j*np.pi/4)[np.newaxis,:]
    X_tilde[:,0] = 0
    return X_tilde

def inversefiltering(x, y, Nfft, Fs, type = 'classical', f1 = 80, f2 = 20e3, duration = 10):
    '''
    Performs inverse filtering.
    Inputs : 
    - x : array, input signal.
    - y : array, output signal.
    - Nfft : int, number of points for the FFT.
    - Fs : float, sampling frequency.
    - type : string, type of analysis performed (Novak or classical).
    - f1 : float, starting frequency if Novak analysis. default : 80 Hz.
    - f2 : float, final frequency if Novak analysis. default : 20 kHz.
    - duration  : float, approximate duration if Novak analysis. default : 10 s.
    '''
    freqvect = np.fft.rfftfreq(n = Nfft, d = 1/Fs)
    Y = np.fft.rfft(y, n = Nfft)/Fs
    if type == 'classical':
        X_tilde = compute_inverse_filter(x, Nfft, Fs)
    elif type == 'Novak':
        X_tilde = compute_inverse_filter_Novak(f1, f2, duration, freqvect)
    H = X_tilde * Y
    h = np.fft.irfft(H,n = Nfft)
    return freqvect, H, h

def decompose_response_Novak(h, ind_center, N_linear):
    """
    Decomposes the response of a weakly non-linear system computed with the SSS method into a linear response and high order terms.
    Note implemented here.
    """
    return


class InverseFiltering:
    """
    General inverse filtering class.
    """
    def __init__(self, Nfft, Fs):
        self.Nfft = Nfft
        self.Fs = Fs
        self.freqvect = np.fft.rfftfreq(n = Nfft, d = 1/Fs)
        self.timevect = np.arange(Nfft)/Fs
    
    def set_input_signal(self,x):
        self.x = x

    def set_output_signal(self,y_sigs):
        self.y_sigs = y_sigs

    def compute_inverse_filter(self):
        X = np.fft.rfft(self.x, self.Nfft)/self.Fs
        epsilon = 1e-2*np.mean(np.abs(X))
        self.X_tilde = (X.conj()/(X*X.conj()+ epsilon))[np.newaxis,:]

    def compute_transfer_function(self):
        if hasattr(self, 'y_sigs') == 0:
            print('error : output signal not defined')
        if hasattr(self,'X_tilde'):
            self.compute_inverse_filter()
        Y_sigs = np.fft.rfft(self.y_sigs, n = self.Nfft)/self.Fs
        self.H = self.X_tilde * Y_sigs

    def compute_IR(self):
        if hasattr(self, 'H') == 0:
            self.compute_transfer_function()
        self.h = np.fft.irfft(self.H, self.Nfft)


class NovakMethod(InverseFiltering): 
    """
    Novak inverse filtering class. Inherits from the general inverse filtering class.
    """
    def __init__(self, Nfft, Fs, f1, f2, duration, duration_fading, duration_linear_IR):
        super().__init__(Nfft, Fs)
        self.f1 = f1
        self.f2 = f2
        self.duration = duration
        self.duration_fading = duration_fading
        self.window =comp_cosine_window(N_time = int(duration*Fs), N_fading = int(duration_fading*Fs), fade_in = True, fade_out = True)
        self.L = round(f1/np.log(f2/f1)*duration)/f1
        self.time_vect = np.arange(0, duration, 1/Fs)
        self.N_linear = nextpow2(duration_linear_IR*Fs) # duration of the truncated linear IR

    def generate_SSS(self):
        self.phi_vect = 2*np.pi*self.f1*self.L*np.exp(self.time_vect/self.L) # instantaneous phase of the signal
        self.x = np.sin(self.phi_vect)*self.window

    def set_output_signal(self, y_sigs):
        super().set_output_signal(y_sigs)

    def compute_inverse_filter(self):
        self.X_tilde = 2*np.sqrt(self.freqvect/self.L)*np.exp( \
            -2*1j*np.pi * self.freqvect* self.L \
            *(1 - np.log(self.freqvect/ self.f1)) \
            + 1j*np.pi/4)[np.newaxis,:]
        self.X_tilde[:,0] = 0
        
    def compute_transfer_function(self):
        if hasattr(self, 'X_tilde') == 0:
            self.compute_inverse_filter()
        super().compute_transfer_function()
    
    def compute_IR(self):
        super().compute_IR()

    def compute_linear_IR(self, indref_IR = None): #, N_linear, indref_IR = None):
        if hasattr(self, 'h') == 0:
            self.compute_IR()
        # Find center of linear IR
        
        if indref_IR == None: # if indref_IR is none, take max of h's RMS value
            h_RMS = np.sqrt(np.mean(self.h**2,axis = 0))
            self.indref_IR = np.argmax(h_RMS)
        else: 
            self.indref_IR = indref_IR
        ind_start = self.indref_IR - self.N_linear // 2
        ind_stop = self.indref_IR + self.N_linear // 2
        if ind_start >= 0:
            
            self.h_lin = self.h[:,ind_start:ind_stop]
            self.timevect_lin = np.arange(ind_start, ind_stop)/self.Fs
        else:
            self.h_lin = np.hstack((self.h[:,ind_start:], self.h[:,:ind_stop]))
            self.timevect_lin = np.arange(ind_start, ind_stop)/self.Fs

    def compute_linear_TF(self):
        if hasattr(self,'h_lin') == 0:
            self.compute_linear_IR()
        self.H_lin = np.fft.rfft(self.h_lin, n = self.N_linear)/self.Fs # attention à donner le déphasage nécessaire
        self.freqvect_lin = np.fft.rfftfreq(n = self.N_linear, d= 1/self.Fs)