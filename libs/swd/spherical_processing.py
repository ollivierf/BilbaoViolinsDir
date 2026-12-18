import numpy as np
import scipy.special as special
from swd import inverse_problems, geotools

#%% Hankel functions

def spherical_hn(n, z):
    """
    Computes the value of the spherical Hankel function of 2nd kind and order n.
    Inputs:
    - n : int, order of the spherical Hankel function,
    - z : array, complex inputs of the function,
    - derivative : boolean or int, gives the order of the desired derivative (False if no differentiation is needed).
    Outputs:
    - hn, array. Value of the spherical Hankel function of 2nd kind and order n at z.
    """
    nu = n + 1/2
    hn = special.hankel2(nu, z)*np.sqrt(np.pi/(2*z)) # eq. 6.57 in Williams, Fourier Acoustics, 1999
    return hn

def spherical_hn_diff(n,z):
    """
    Computes the derivative of the spherical Hankel function of 2nd kind and order n according .
    Inputs:
    - n : int, order of the spherical Hankel function,
    - z : array, complex inputs of the function,
    Outputs:
    - hn_diff, float. Value of the derivative of the spherical Hankel function of 2nd kind and order n at z.
    """
    hn_diff = 1/(2*n+1)*(n*spherical_hn(n-1,z) - (n+1)*spherical_hn(n+1,z)) # see e.g. eq 6.69 in Williams, Fourier Acoustics, 1999
    return hn_diff

#%% Far-field criterion

def compute_farfield_cuton_kr(N_SH_max):
    '''
    Computes the analytical values of kr where the Hankel functions start behaving as in the far-field based
    on the near-field/far-field asymptote crossing. More information in the Forum paper
    Inputs : 
    - N_SH_max : int, maximal SH order where to compute the cut-on kr.
    Output : 
    - kr_farfield : (N_SH_max) array of far-field cut-on values for the Hankel functions.
    '''
    n = np.arange(N_SH_max+1, dtype = int)
    kr_farfield = (special.factorial(2*n)/(2**n*special.factorial(n)))**(1/n) # eqs. 7 and 8 in Hartenstein et al FA 2023  
    kr_farfield[0] = 0
    return kr_farfield

def compute_N_SH_vect(freqvect, N_SH_max, rmin, c0 = 343):
    '''
    Computes an array of truncation orders chosen according to the far-field criterion.
    Inputs : 
    - freqvect : (N_freq) array of frequencies,
    - N_SH_max : int, maximal SH order where to compute the cut-on kr.
    - rmin : float, radius given to the criterion.
    - c0 : float, speed of sound. Default : 343.
    Output : 
    - N_SH_vect : (N_k) array of truncation orders.
    '''
    kr_farfield = compute_farfield_cuton_kr(N_SH_max)
    freqvect_farfield = c0*kr_farfield/(2*np.pi*rmin) # eq 9 in Hartenstein et al FA 2023
    N_freq =  len(freqvect)
    N_SH_vect = np.zeros(N_freq, dtype = int)
    for ind_freq in range(N_freq): # pour une fréquence donnée
        ind_N = -1 # on parcourt les ordres SH du plus grand au plus petit
        while freqvect[ind_freq] < freqvect_farfield[ind_N] and ind_N > - N_SH_max - 1: # dès que la fréquence d'étude est supérieure ou égale à la fréquence d'activation de l'ordre, on arrête
            ind_N -=1 # on parcourt les ordres SH du plus grand au plus petit
        N_SH_vect[ind_freq] = N_SH_max + ind_N + 1
    return N_SH_vect

#%% Transfer matrices


def compute_SphericalHarmonics_matrix(angles_field, N_SH):
    '''
    Computes a matrix of spherical harmonics (order n and degree m at column n(n+1) + m) at given direction (corresponding to lines of the matrix).
    Inputs : 
    - angles_field : (N_fieldpoints,2) array of directions (first column : elevation angle theta, second column : azimuth angle),
    - N_SH : int, maximum order for the spherical harmonics.
    Output :
    - Ymn : (N_fieldpoints, (N_SH+1)**2) array, matrix of spherical harmonics
    '''
    N_fieldpoints = angles_field.shape[0]
    Ymn = np.empty((N_fieldpoints,(N_SH+1)**2),dtype = complex)
    for n in range(N_SH+1):
        for m in range(n+1):
            Ymn[:,n*(n+1)-m] = special.sph_harm(-m,n,angles_field[:,1],angles_field[:,0]).squeeze()
            Ymn[:,n*(n+1)+m] = special.sph_harm(m,n,angles_field[:,1],angles_field[:,0]).squeeze()
    return Ymn

def compute_SphericalHankel_matrix(radius_field, kvect, N_SH):
    '''
    Computes a matrix of spherical hankel functions (order n and degree m at column n(n+1) + m) at given positions (corresponding to lines of the matrix).
    Inputs : 
    - radius_field : (N_fieldpoints,) array of radii,
    - k_vect : (N_k,) array of wavenumbers,
    - N_SH : int, maximum order for the spherical harmonics.
    Output :
    - h : (N_fieldpoints, (N_SH+1)**2) array, matrix of spherical harmonics
    '''
    N_k = len(kvect)
    Nfieldpoints = radius_field.shape[0]
    h  = np.empty((Nfieldpoints,(N_SH+1)**2, N_k), dtype = complex)
    for n in range(N_SH+1):
        hn = spherical_hn(n,radius_field[:,np.newaxis]*kvect[np.newaxis,:])
        h[:,n*(n+1)-n:n*(n+1)+n+1,:] = hn[:,np.newaxis,:]
    return h

def compute_SphericalWavesbasis_origin_to_field(XYZ_field, kvect, N_SH, SH_center = np.array([0,0,0], dtype = float)):
    '''
    Computes a matrix of spherical waves (order n and degree m at column n(n+1) + m) between the origin and given field points (corresponding to lines of the matrix).
    Inputs : 
    - XYZ_field : (N_fieldpoints,3) array of field positions in cartesian coordinates,
    - k_vect : (N_k) array of wavenumbers.
    - N_SH : int, maximum order for the spherical harmonics.
    Output : 
    - H : (N_fieldpoints, (N_SH+1)**2) array, matrix of spherical waves.
    '''
    # Get spherical coordinates
    XYZ_centered = XYZ_field - SH_center[np.newaxis,:]
    XYZ_field_sph = geotools.cart2sph(XYZ_centered)
    radius_field = XYZ_field_sph[:,0]
    angles_field = XYZ_field_sph[:,1:]
    # Compute spherical harmonics and Hankel functions on field points
    Ymn = compute_SphericalHarmonics_matrix(angles_field, N_SH)
    hn = compute_SphericalHankel_matrix(radius_field, kvect, N_SH)
    # Deduce a matrix of spherical waves on field points
    H_origin_to_field = Ymn[:,:,np.newaxis]*hn
    return H_origin_to_field

#%% SWD estimation

def compute_SHcoefs(pmeas, H, N_SH_vect = [], lambda_reg = 0, regularization = 'tikhonov'):
    '''
    Estimates spherical wave coefficients from measurements.
    Inputs : 
    - p_meas : (N_fieldpoints, N_k) array of measurements,
    - H : (N_fieldpoints, N_SH_max, N_k) array : H[:,:,ind_k] is the model matrix correponding at frequency index N_k.
    - N_SH_vect : (N_k) array of SH truncation orders for each freq. If empty, the chosen order is the max order in H.
    - lambda_reg : float, regularization coefficient.
    - regularization : string, specifies the regularization method to apply.
    Output : 
    - SH_coefs : ((N_SH+1)**2, N_k) array of estimated SH coefficients.
    '''
    N_k = pmeas.shape[1]
    if len(N_SH_vect) == 0:
        N_SH_max = int(np.sqrt(H.shape[1])) -1
        N_SH_vect = N_SH_max*np.ones(N_k, dtype = int)
    else:
        N_SH_max = np.max(N_SH_vect)
    SH_coefs = np.zeros(((N_SH_max+1)**2, N_k), dtype = complex)
    if regularization == 'tikhonov':
        for ind_k in range(N_k):
            N_SH = N_SH_vect[ind_k]
            H_k = H[:,:(N_SH+1)**2, ind_k]
            y_k = pmeas[:,ind_k]
            SH_coefs[:(N_SH+1)**2, ind_k] = inverse_problems.tikhonov_solution(y = y_k, H = H_k,lambda_reg = lambda_reg)
    else:
        print('This regularization method is not implement yet.. Using Tikhonov instead')
        SH_coefs = compute_SHcoefs(pmeas = pmeas, H = H, N_SH_vect=N_SH_vect, lambda_reg = lambda_reg)

    return SH_coefs

def compute_SHcoefs_VariableLbdas(pmeas, H, N_SH_vect = [], lambda_reg = [], regularization = 'tikhonov'):
    '''
    Estimates spherical wave coefficients from measurements.
    Inputs : 
    - p_meas : (N_fieldpoints, N_k) array of measurements,
    - H : (N_fieldpoints, N_SH_max, N_k) array : H[:,:,ind_k] is the model matrix correponding at frequency index N_k.
    - N_SH_vect : (N_k) array of SH truncation orders for each freq. If empty, the chosen order is the max order in H.
    - lambda_reg : (N_k) array of regularization coefficients for each frequency.
    - regularization : string, specifies the regularization method to apply.
    Output : 
    - SH_coefs : ((N_SH+1)**2, N_k) array of estimated SH coefficients.
    '''
    N_k = pmeas.shape[1]
    if len(N_SH_vect) == 0:
        N_SH_max = int(np.sqrt(H.shape[1])) -1
        N_SH_vect = N_SH_max*np.ones(N_k, dtype = int)
    else:
        N_SH_max = np.max(N_SH_vect)
    SH_coefs = np.zeros(((N_SH_max+1)**2, N_k), dtype = complex)
    if regularization == 'tikhonov':
        for ind_k in range(N_k):
            N_SH = N_SH_vect[ind_k]
            H_k = H[:,:(N_SH+1)**2, ind_k]
            y_k = pmeas[:,ind_k]
            lam_k = lambda_reg[ind_k] if len(lambda_reg) > 0 else 0
            SH_coefs[:(N_SH+1)**2, ind_k] = inverse_problems.tikhonov_solution(y = y_k, H = H_k,lambda_reg = lam_k)
    else:
        print('This regularization method is not implement yet.. Using Tikhonov instead')
        SH_coefs = compute_SHcoefs(pmeas = pmeas, H = H, N_SH_vect=N_SH_vect, lambda_reg = lambda_reg)

    return SH_coefs

#%% Field reconstruction

def compute_field_from_SH_coefs_at_origin(cmn, XYZ_field, kvect, SH_center = np.array([0,0,0], dtype = float)):
    '''
    Reconstructs the pressure field at given positions given a set of spherical wave coefficients.
    Inputs :
    - cmn : ((N_SH+1)**2, N_k) array of SH coefficients at the origin,
    - XYZ_field : (N_fieldpoints,3) array, grid of positions where to evaluate the pressure. 
    - kvect : (N_k,) array of wavenumbers,
    - SH_center : (3,) array of SH center position.
    Output : 
    - p_field : (N_q, N_k) array, directivity function on a grid for the input frequencies.
    '''
    N_k = len(kvect)
    N_SH = int(np.sqrt(cmn.shape[0]) - 1)
    # build a transfer matrix between SH coefs and far-field
    
    H_origin_to_field = compute_SphericalWavesbasis_origin_to_field(XYZ_field, kvect, N_SH, SH_center=SH_center, )
    
    p_field = np.zeros(((XYZ_field.shape[0], N_k)), dtype = complex)
    for ind_k in range(N_k):
        p_field[:, ind_k] = H_origin_to_field[:,:,ind_k]@cmn[:, ind_k] 
    return p_field

#%% Compute FFD function from the SWD

def compute_FFD_transfer_matrix(angles_look, N_SH):
    '''
    Computes a transfer matrix from the spherical wave decomposition to the far-field directivity function on a given angular grid.
    Inputs : 
    - angles_look : (N_angles,3) array of directions in the spherical coordinate systems.
    - N_SH : int, maximum order for the spherical harmonics.
    Output : 
    - H : (N_angles, (N_SH+1)**2) array, matrix of approximated spherical waves in the far-field.
    '''
    # build a transfer matrix between SH coefs and far-field
    Ymn = compute_SphericalHarmonics_matrix(angles_look, N_SH)
    # Computes far-field phase factors for each SH index
    phase_factor = np.zeros((N_SH + 1 )**2, dtype = complex)
    for n in range(N_SH+1):
            temp = (1j)**(n+1)*np.ones((1,2*n+1))
            phase_factor[n*(n+1)-n:n*(n+1)+n+1] = temp #.swapaxes(1,2)
    H_farfield_dir = Ymn*phase_factor
    return H_farfield_dir


def compute_Dinf_from_SH_coefs_at_origin(cmn, angles_look, kvect):
    '''
    Computes a far-field directivity function on a grid based on SH coefficients at the origin of the coordinate system.
    Inputs :
    - cmn : ((N_SH+1)**2, N_k) array of SH coefficients at the origin,
    - angles_look : (N_l,2) array, grid of directions where to evaluate the directivity function (first column : elevation angle, second column : azimuth angle). 
    - kvect : (N_k,) array of wavenumbers.
    Output : 
    - Dinf : (N_l, N_k) array, directivity function on a grid for the input frequencies.
    '''
    N_k = len(kvect)
    N_SH = int(np.sqrt(cmn.shape[0]) - 1)
    H_farfield_dir = compute_FFD_transfer_matrix(angles_look=angles_look, N_SH=N_SH)

    Dinf = np.zeros(((angles_look.shape[0], N_k)), dtype = complex)
    for ind_k in range(N_k):
        Dinf[:, ind_k] = H_farfield_dir@cmn[:, ind_k] 
    return Dinf

#%% SWD metrics

def compute_truncated_SWD_energy(SH_coefs):
    '''
    Computes the ratios gamma(N) of the energy in a SWD truncated at order N<N_SH_max to the total energy in the SWD up to order N_SH.
    Inputs: 
    - SH_coefs : ((N_SH_max+1)**2, N_freq) array, each column is a SWD at a given frequency.
    Outputs :
    - ratio_energy_truncation : ((N_SH_max+1)**2, N_freq) array of energy ratios at given orders (lines) and frequencies (columns).
    '''
    N_SH_max = int(np.sqrt(SH_coefs.shape[0]-1))
    Nfreq = SH_coefs.shape[1]
    SH_orders = np.arange(N_SH_max+1)
    energy_truncation = np.zeros((N_SH_max+1,Nfreq)) # Eq in Bellows FA 2023 (eq. 5)

    for n in SH_orders:
        energy_truncation[n,:] = np.sum(np.abs(SH_coefs[:(n+1)**2,:])**2, axis = 0) # Eq in Bellows FA 2023 (eq. 5)

    ratio_energy_truncation = energy_truncation / np.sum(np.abs(SH_coefs)**2, axis = 0) # gamma in Bellows FA 2023 (eq. 7)
    print(energy_truncation.shape, ratio_energy_truncation.shape)
    return ratio_energy_truncation

def compute_En(SH_coefs):
    '''
    Computes the cumulated energy of all degrees at the orders N<N_SH_max, where N_SH_max is the maximal order of the SWD.
    Inputs: 
    - SH_coefs : ((N_SH_max+1)**2, N_freq) array, each column is a SWD at a given frequency.
    Outputs :
    - energy_in_order : ((N_SH_max+1)**2, N_freq) array of energies at given orders (lines) and frequencies (columns).
    '''
    N_SH_max = int(np.sqrt(SH_coefs.shape[0]-1))
    Nfreq = SH_coefs.shape[1]
    SH_orders = np.arange(N_SH_max+1)
    energy_in_order = np.zeros((N_SH_max+1,Nfreq)) # Eq in Bellows FA 2023 (eq. 5)

    for n in SH_orders:
        energy_in_order[n,:] = np.sum(np.abs(SH_coefs[(n+1)*n:(n+1)**2,:])**2, axis = 0) # Eq in Bellows FA 2023 (eq. 5)

    return energy_in_order

#%% Directivity metrics

def compute_axis_symmetrical_energy_ratio(SH_coefs):
    '''
    Computes the ratio of the energy in axisymmetrical terms of a SWD to the total energy in the SWD.
    Inputs: 
    - SH_coefs : ((N_SH_max+1)**2, N_freq) array, each column is a SWD at a given frequency.
    Outputs :
    - ratio_energy_truncation : N_freq array of axis-symmetrical to total energy in a SWD.
    '''
    N_SH_max = int(np.sqrt(SH_coefs.shape[0]-1))
    Nfreq = SH_coefs.shape[1]
    SH_orders = np.arange(N_SH_max+1)
    energy_axis_symmetrical = np.zeros((N_SH_max+1,Nfreq)) 

    for n in SH_orders:
        energy_axis_symmetrical[n,:] = np.abs(SH_coefs[n*(n+1),:])**2 # axis-symmetrical energy

    ratio_energy_axis_symmetrical = np.sum(energy_axis_symmetrical, axis = 0) / np.sum(np.abs(SH_coefs)**2, axis = 0)#energy_axis_symmetrical / energy_in_orders

    return ratio_energy_axis_symmetrical


def compute_DI(directivity_function, integration_weights, scale = 'dB'):
    '''
    Computes the Directivity Index (DI) based on the directivity function (Eq. 3.37 in Matthieu Hartenstein's thesis), 
    relative to the energy at the maximal radiation direction (MRD).
    Inputs : 
    - directivity_function : (N_angles, Nfreq) array of directivity function sampled at given angles (lines) and frequencies (columns).
    - integration_weights : (N_angles) array of integration weights for the angles of interest.
    - scale : string, specifies the scale of the DI ('dB' for decibels, anything else for linear).
    Outputs : 
    - DI : N_freq array of DIs at different frequencies.
    '''
    num = np.max(np.abs(directivity_function)**2, axis = 0)
    den = np.sum(np.abs(directivity_function)**2 * integration_weights, axis = 0) / (4*np.pi)
    DI = num/den
    if scale =='dB':
        return 10*np.log10(DI)
    else:
        return DI

def compute_FBR(directivity_function, integration_angles, integration_weights, scale = 'dB'):
    '''
    Computes the Front-to-Back Ratio (FBR) based on the directivity function (Eq. 3.39 in Matthieu Hartenstein's thesis).
    Inputs : 
    - directivity_function : (N_angles, Nfreq) array of directivity function sampled at given angles (lines) and frequencies (columns).
    - integration_angles : (N_angles,2) array of directions in the spherical coordinate system.
    - integration_weights : (N_angles) array of integration weights for the angles of interest.
    - scale : string, specifies the scale of the FBR ('dB' for decibels, anything else for linear).
    Outputs : 
    - FBR : N_freq array of FBRs at different frequencies.
    '''
    indices_front = integration_angles[:,0] < np.pi/2
    indices_back = integration_angles[:,0] > np.pi/2
    energy_front = np.sum(integration_weights[indices_front]*np.abs(directivity_function[indices_front,:])**2, axis = 0)
    energy_back = np.sum(integration_weights[indices_back]*np.abs(directivity_function[indices_back,:])**2, axis = 0)

    FBR = energy_front / energy_back
    if scale == 'dB':
        return 10*np.log10(FBR)
    else:
        return FBR
    
def compute_UDR(directivity_function, integration_angles, integration_weights, scale = 'dB'):
    '''
    Computes the Upward-to-Downward Ratio (UDR) based on the directivity function (Eq. 3.39 in Matthieu Hartenstein's thesis).
    Inputs : 
    - directivity_function : (N_angles, Nfreq) array of directivity function sampled at given angles (lines) and frequencies (columns).
    - integration_angles : (N_angles,2) array of directions in the spherical coordinate system.
    - integration_weights : (N_angles) array of integration weights for the angles of interest.
    - scale : string, specifies the scale of the UDR ('dB' for decibels, anything else for linear).
    Outputs : 
    - UDR : N_freq array of UDRs at different frequencies.
    '''
    indices_up = integration_angles[:,1] < np.pi
    indices_down = integration_angles[:,1] >= np.pi
    energy_up = np.sum(integration_weights[indices_up]*np.abs(directivity_function[indices_up,:])**2, axis = 0)
    energy_down = np.sum(integration_weights[indices_down]*np.abs(directivity_function[indices_down,:])**2, axis = 0)

    UDR = energy_up / energy_down
    if scale == 'dB':
        return 10*np.log10(UDR)
    else:
        return UDR
    
def compute_LRR(directivity_function, integration_angles, integration_weights, scale = 'dB'):
    '''
    Computes the Left-to-Right Ratio (LRR) based on the directivity function (Eq. 3.39 in Matthieu Hartenstein's thesis).
    Inputs : 
    - directivity_function : (N_angles, Nfreq) array of directivity function sampled at given angles (lines) and frequencies (columns).
    - integration_angles : (N_angles,2) array of directions in the spherical coordinate system.
    - integration_weights : (N_angles) array of integration weights for the angles of interest.
    - scale : string, specifies the scale of the LRR ('dB' for decibels, anything else for linear).
    Outputs : 
    - LRR : N_freq array of LRRs at different frequencies.
    '''
    indices_left = np.logical_or(integration_angles[:,1]<np.pi/2, integration_angles[:,1] > 3*np.pi/2)
    indices_right = np.logical_and(integration_angles[:,1] > np.pi/2, integration_angles[:,1] < 3*np.pi/2)
    energy_left = np.sum(integration_weights[indices_left]*np.abs(directivity_function[indices_left,:])**2, axis = 0)
    energy_right = np.sum(integration_weights[indices_right]*np.abs(directivity_function[indices_right,:])**2, axis = 0)

    LRR = energy_left / energy_right
    if scale == 'dB':
        return 10*np.log10(LRR)
    else:
        return LRR

