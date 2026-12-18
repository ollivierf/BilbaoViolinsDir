import numpy as np
import scipy.special as special
from swd import spherical_processing, geotools

import warnings

#%% Field radiated by a spherical cap

def comp_SHcoefs_velocity_on_baffle_piston_sphericalbaffle(k, r_sphere = 8e-2, r_opening = 2e-2, N_SH_max = 12, Wdot = 1):
    """
    Computes the SWD of the spherical baffle model.
    Inputs :
    - k : (K,) array of wavenumbers,
    - r_sphere : float, radius of the spherical baffle,
    - r_opening : float, piston radius,
    - N_SH_max : float, maximum SH order,
    - Wdot : float, velocity of the piston.
    Outputs : 
    - W : ((N_SH_max+1)^2) array, coefficients of the SWD.
    """
    # Get piston angular opening
    alpha_piston = np.arcsin(r_opening/r_sphere) # half piston aperture (mouth opening)
    W = np.empty(N_SH_max+1, dtype = complex)
    W[0] = (1-np.cos(alpha_piston))*Wdot
    W[1:] = (special.eval_legendre(np.arange(N_SH_max),np.cos(alpha_piston)) - special.eval_legendre(np.arange(2,N_SH_max+2),np.cos(alpha_piston)))*Wdot 
    return W
    
def comp_pressurefield_piston_sphericalbaffle(fieldpos, k, r_sphere = 8.5e-2, r_opening = 2e-2, Wdot = 1, N_SH_max = None, source_center = np.array([0,0,0]), c0 = 343, rho0 = 1.293):
    """
    Computes the pressure field due to a piston on a spherical baffle at given field positions.
    Inputs :
    - fieldpos : (Q,3) array of the cartesian coordinates of the field positions,
    - k : (K,) array of wavenumbers,
    - r_sphere : float, radius of the spherical baffle,
    - r_opening : float, piston radius,
    - Wdot : float, velocity of the piston,
    - N_SH_max : float, maximum SH order,
    - source_center : (3,) array, center of the source
    """
    N_SH_lim = 100 # 250
    # SH spectrum
    K = k.shape[0] # Number of frequencies
    Npos = fieldpos.shape[0]
    # Get spherical coordinates of the field positions
    fieldpos_sph = geotools.cart2sph(fieldpos - source_center)
    rq = fieldpos_sph[:,0][:, np.newaxis]
    thetaq = fieldpos_sph[:,1][:, np.newaxis]
    rmax = np.max(rq)
    # Get piston angular opening
    if N_SH_max == None:
            N_SH_max = int(k.max()*rmax) # maximal SH order needed for this experiment

    # build SH spectrum
    
    if N_SH_max > N_SH_lim:
        warnings.warn('Be aware that the truncation index might not be sufficient for the current value of kr. \n Max. kr to avoid computaional errors: %d. Current value of kr : %d'%(N_SH_lim, N_SH_max))
        N_SH_max = N_SH_lim
    W = comp_SHcoefs_velocity_on_baffle_piston_sphericalbaffle(k = k, r_sphere=r_sphere, r_opening=r_opening, N_SH_max=N_SH_max, Wdot = Wdot)
    # Generate pressure field
    p_meas = np.zeros((Npos, K), dtype = complex)
    for ind_freq in range(K): # for each frequency
        k_freq = k[ind_freq]
        N_SH_freq = int(k_freq*rmax) # compute a max SH order
        if N_SH_freq > N_SH_lim:
            N_SH_freq = N_SH_lim
        SH_orders_freq = np.arange(N_SH_freq+1, dtype = int) 
        SHcoefs_velocity_on_baffle = W[:N_SH_freq +1] # SH coefs of the velocity at the surface of the baffle
        SHcoefs_pressure = SHcoefs_velocity_on_baffle/spherical_processing.spherical_hn_diff(SH_orders_freq,k_freq*r_sphere) # SH coefs of the pressure at the origin (cmn)
        # build a SH basis matrix
        Pn =  special.eval_legendre(SH_orders_freq,np.cos(thetaq))
        hn = spherical_processing.spherical_hn(SH_orders_freq,k_freq*rq)
        H = Pn*hn
        p_meas[:, ind_freq] = -1j*rho0*c0*H@SHcoefs_pressure
    return p_meas 


# def comp_SHcoefs_velocity_on_baffle_piston_sphericalbaffle(k, r_sphere = 8e-2, r_opening = 2e-2, N_SH_max = 12, Wdot = 1):
#     # Get piston angular opening
#     alpha_piston = np.arcsin(r_opening/r_sphere) # half piston aperture (mouth opening)
#     W = np.empty(N_SH_max+1, dtype = complex)
#     W[0] = (1-np.cos(alpha_piston))*Wdot # eq 6.133 in Williams
#     W[1:] = (special.eval_legendre(np.arange(N_SH_max),np.cos(alpha_piston)) - special.eval_legendre(np.arange(2,N_SH_max+2),np.cos(alpha_piston)))*Wdot # eq. 6.133 in Williams
#     return W


# def comp_pressurefield_piston_sphericalbaffle(fieldpos, k, r_sphere = 8.5e-2, r_opening = 2e-2, Wdot = 1, N_SH_max = None, source_center = np.array([0,0,0]), c0 = 343, rho0 = 1.293):
#     """
#     Computes the pressure field due to a piston on a spherical baffle at given field positions.
#     Inputs :
#     - fieldpos : (Q,3) array of the cartesian coordinates of the field positions,
#     - k : (K,) array of wavenumbers,
#     - r_sphere : float, radius of the spherical baffle,
#     - r_opening : float, piston radius,
#     - Wdot : float, velocity of the piston,
#     - N_SH_max : float, maximum SH order,
#     - source_center : (3,) array, center of the source
#     """
#     N_SH_lim = 100 # 250
#     # SH spectrum
#     K = k.shape[0] # Number of frequencies
#     Npos = fieldpos.shape[0]
#     # Get spherical coordinates of the field positions
#     fieldpos_sph = geotools.cart2sph(fieldpos - source_center)
#     rq = fieldpos_sph[:,0][:, np.newaxis]
#     thetaq = fieldpos_sph[:,1][:, np.newaxis]
#     rmax = np.max(rq)
#     # Get piston angular opening
#     if N_SH_max == None:
#             N_SH_max = int(k.max()*rmax) # maximal SH order needed for this experiment

#     # build SH spectrum
    
#     if N_SH_max > N_SH_lim:
#         warnings.warn('Be aware that the truncation index might not be sufficient for the current value of kr. \n Max. kr to avoid computaional errors: %d. Current value of kr : %d'%(N_SH_lim, N_SH_max))
#         N_SH_max = N_SH_lim
#     W = comp_SHcoefs_velocity_on_baffle_piston_sphericalbaffle(k = k, r_sphere=r_sphere, r_opening=r_opening, N_SH_max=N_SH_max, Wdot = Wdot)
#     # Generate pressure field
#     p_meas = np.zeros((Npos, K), dtype = complex)
#     for ind_freq in range(K): # for each frequency
#         k_freq = k[ind_freq]
#         N_SH_freq = np.ceil(k_freq*rmax) # compute a max SH order
#         if N_SH_freq > N_SH_lim:
#             N_SH_freq = N_SH_lim
#         SH_orders_freq = np.arange(N_SH_freq+1, dtype = int) 
#         SHcoefs_velocity_on_baffle = W[:N_SH_freq +1] # SH coefs of the velocity at the surface of the baffle 
#         SHcoefs_pressure = -1j*rho0*c0*SHcoefs_velocity_on_baffle/spherical_processing.spherical_hn_diff(SH_orders_freq,k_freq*r_sphere) # SH coefs of the pressure at the origin (cmn, eq. 3.50 and 3.51)
#         # build a SH basis matrix
#         Pn =  special.eval_legendre(SH_orders_freq,np.cos(thetaq))
#         hn = spherical_processing.spherical_hn(SH_orders_freq,k_freq*rq)
#         H = Pn*hn
#         p_meas[:, ind_freq] = H@SHcoefs_pressure #*(-1j*rho0*c0)
#     return p_meas 

#%% Add sensor noise to the measured pressures

def comp_noise_on_sensors(p,fieldpos, k, SNR = 30, noisetype = 'sensor', N_diffuse = 100):
    """ 
    Computes a noise distribution at given field positions.
    Inputs : 
    - p : (Q,K) array of pressure at the Q field positions and K frequencies,
    - fieldpos : (Q,3) array of the cartesian coordinates of the field positions,
    - noisetype : string, type of noise ('sensor' or 'diffuse'),
    - k : (Q,) array of wavenumbers,
    - N_diffuse : int, number of plane waves in the diffuse sound field model,
    - SNR : float, desired signal-to-noise ratio (in dB).
    Outputs:
    - n : (Q,K) array of noise at the field positions.
    """
    Q = fieldpos.shape[0]
    K = k.shape[0]
    ## Build an additive noise
    if noisetype =='sensor':
        # Simple sensor noise model
        n = np.random.rand(Q,K) + 1j*np.random.rand(Q,K)
    elif noisetype == 'diffuse':
        A_diffuse = np.random.rand(K,N_diffuse) # amplitudes
        phase_diffuse = np.random.rand(K,N_diffuse)*2*np.pi #phases
        sphsampling_filename = "min_energy_100pts.txt" # Name of the data file containing the positions 
        # of the microphones (minimal energy distribution, data from https://web.maths.unsw.edu.au/~rsw/Sphere/Energy/index.html)
        sphsampling_pos = geotools.import_coordinates(working_dir + "\\..\\data\\" + sphsampling_filename)[0] #TODO : FIX THIS
        # Amplitude and phase 
        alpha = A_diffuse*np.exp(1j*phase_diffuse)
        # radial dependency
        k_diffuse = sphsampling_pos[:,:,np.newaxis] * k[np.newaxis,:]
        EXP = np.exp(-1j*fieldpos @ k_diffuse).swapaxes(0,2).swapaxes(0,1)
        n = np.sum(EXP*alpha, axis = 2)
            ## Normalize noise according to the required SNR
    n = adjust_noise_amp(p,n,SNR)
    return n

def adjust_noise_amp(p, n, SNR):
    """
    Adjusts the amplitude of a noise array relatively to the amplitude of a pressure array and to a desired SNR.
    Inputs : 
    - p : (Q,K) array of measured pressure at Q positions and K frequencies,
    - n : (Q,K) array of noise at the Q positions and K frequencies,
    - SNR : float, desired signal-to-noise ratio (in dB).
    Outputs :
    - n : (Q,K) array, the noise vector at desired SNR.
    """
    p_nonan = np.copy(p)
    p_nonan[np.isnan(p)] = 0
    for ii in range(p.shape[1]):
        n[:,ii] = np.sqrt(np.mean(np.abs(p_nonan[:,ii])**2)/np.mean(np.abs(n[:,ii])**2))*10**(-SNR/20)*n[:,ii]
    return n

