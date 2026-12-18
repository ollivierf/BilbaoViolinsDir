import numpy as np
import matplotlib.pyplot as plt

#%% Parameters
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors


from swd import geotools

lCols = np.flip(plt.cm.viridis(np.linspace(0.2, 0.9, 6)),axis = 0)

LW = 3 # 4
FS_title = 20
FS_label = 14
FS_ticks = 14

FS_tex = 10 
FS = FS_tex * 72/72.27

plt.rcParams['lines.linewidth'] = LW
plt.rcParams['xtick.labelsize']  = FS# 20
plt.rcParams['ytick.labelsize'] = FS # 20
plt.rcParams['axes.labelsize'] = FS#20
plt.rcParams['axes.titlesize'] = FS #20
plt.rcParams['legend.fontsize'] = FS #20



colormap = 'viridis'
colors = plt.cm.viridis(np.linspace(0.01,0.99,4))
# colors = colors[[0, 3, 2, 1]]
colors = colors[[0, 3, 1, 2]]

text_width = 6.5 # inch

# Plot array
colors = np.flip(plt.cm.viridis(np.linspace(0.2, 0.9, 6)),axis = 0)

def plot_array(XYZmics, ax):
    """
    Plots the positions of a microphone array.
    Inputs : 
    - XYZmics : array of microphone positions (lines) in the cartesian coordinate system (columns)
    - ax : matplotlib axes object corresponding to the subplot where to plot the positions.
    Outputs : None
    """
    ax.scatter(XYZmics[:,0], XYZmics[:,1],XYZmics[:,2], s = 10, c = colors[-2,:][None,:], alpha = 1)
    ax.set_xlabel('x (m)')
    ax.set_xlabel('y (m)')
    ax.set_xlabel('z (m)')

# Plot spherical cap

def plot_spherical_cap(center = np.array([0,0,0]), radius_baffle = 7.5e-2, radius_piston = 2e-2, zdir = 'z',ax = None):
    """
    Plots a representation of the spherical cap model.
    Inputs : 
    - radius_baffle : float, radius of the spherical baffle. Default : 7.5cm.
    - radius_piston : float, radius of the vibrating piston. Default : 2cm.
    - zdir : string, direction of the radiation axis. Values : 'x', 'y', and 'z' (default).
    - ax : matplotlib axes object.
    Outputs : None
    """
    Ntheta = 50
    Nphi = 100
    # draw baffle in gray
    theta = np.linspace(np.pi/Ntheta,np.pi,Ntheta)
    phi = np.linspace(0,2*np.pi,Nphi)
    T,P = np.meshgrid(theta, phi)
    x_baffle = radius_baffle*np.cos(P)*np.sin(T)
    y_baffle = radius_baffle*np.sin(P)*np.sin(T)
    z_baffle = radius_baffle*np.cos(T)
    # add piston in red
    alpha_piston = np.arcsin(radius_piston/radius_baffle)
    theta = np.linspace(alpha_piston/Ntheta,alpha_piston,Ntheta)
    phi = np.linspace(0,2*np.pi,Nphi)
    T,P = np.meshgrid(theta, phi)

    x_cap = radius_baffle*np.cos(P)*np.sin(T)
    y_cap = radius_baffle*np.sin(P)*np.sin(T)
    z_cap = radius_baffle*np.cos(T)

    if zdir == 'z':
        ax.plot_surface(x_baffle,y_baffle,z_baffle, color = 'gray', zorder = 1, alpha = 0.3)
        ax.plot_surface(x_cap,y_cap,z_cap, color = 'k', zorder = 0, edgecolor = 'k', linewidth = .05, alpha = .7)
    elif zdir == 'x':
        ax.plot_surface(z_baffle,x_baffle,y_baffle, color = 'gray', zorder = 1, alpha = 0.3)
        ax.plot_surface(z_cap,x_cap,y_cap, color = 'k', zorder = 0, edgecolor = 'k', linewidth = .05, alpha = .7)
    elif zdir == 'y':
        ax.plot_surface(y_baffle,z_baffle,x_baffle, color = 'gray', zorder = 1, alpha = 0.3)
        ax.plot_surface(y_cap,z_cap,x_cap, color = 'k', zorder = 0, edgecolor = 'k', linewidth = .05, alpha = .7)

#%% Graphical representations of a directivity function


# directivity balloon

def draw_directivity_balloon(dir_func, angular_grid = np.array([]), nbtheta = 51, nbphi = 51, fig = None, ax = None, scale = 'dB', dynamic_range = 36, ref_sphere  = False, phase = False, colorbar = True): 
    '''
    Draws the balloon plot of a given directivity function.
    Inputs :
    - dir_func : N_angles array of directivity values.
    - angular_grid : (N_angles,2) array of directions in the spherical coordinate system. Default : empty array.
    - nbtheta : int, number of angles in the elevation direction. Default : 51
    - nbphi : int, number of angles in the azimuthal direction. Default : 51.
    - fig : matplotlib figure object or None. Default : None
    - ax : matplotlib axes object or None. Default : None.
    - scale : string, specifies the scale of the directivity function ('dB' for decibels, anything else for linear).
    - dynamic_range : float, dynamic range of the balloon plot representation.
    - ref_sphere : bool, sphecifies whether or not to draw a sphere at the reference level (0 dB). Default : False. True is not implemented.
    - phase : bool, specifies whether or not to represent the phase of the directivity function. Default : False. True is not implemented.
    - colorbar : bool, specifies whether or not to draw the colorbar. Default : True.
    Output : 
    - fig : matplotlib figure object, or None if not specified as input.
    - ax  : matplotlib axes object.
    '''
    if ax == None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection = '3d')

    ax.set_axis_off()
    if angular_grid.shape[0] == 0:
        theta_range = np.linspace(0,np.pi, nbtheta)
        phi_range = np.linspace(0,2*np.pi, nbphi)
        theta_grid, phi_grid = np.meshgrid(theta_range, phi_range)
        theta_grid = theta_grid.reshape(nbphi*nbtheta,1)
        phi_grid = phi_grid.reshape(nbphi*nbtheta,1)
        angular_grid = np.hstack((theta_grid, phi_grid))

    look_angles = angular_grid
    coords_cart_sph = geotools.sph2cart(look_angles)

    if scale == 'dB':
        Rmax = dynamic_range
        L = 20*np.log10(np.abs(dir_func[:,np.newaxis])/np.max(np.abs(dir_func)))
        L[L<-dynamic_range] = -dynamic_range 
        R = Rmax + L 
    else:
        Rmax = 1
        R = np.abs(dir_func[:,np.newaxis])/np.max(np.abs(dir_func))
    coords_cart_func = coords_cart_sph*R

    X = coords_cart_func[:,2].reshape((nbphi, nbtheta))
    Y = coords_cart_func[:,0].reshape((nbphi, nbtheta))
    Z = coords_cart_func[:,1].reshape((nbphi, nbtheta))


    if ref_sphere:
        print('not implemented yet.')
    if phase == False:
        R_mesh = np.sqrt(X**2+Y**2+Z**2) - 1
        R_normalized = R_mesh / np.max(R_mesh)
        N = interp_array(R_normalized)[1::2,1::2]
        surf = ax.plot_surface(X, Y , Z, alpha = 1, linewidth =0., facecolors = plt.cm.viridis(N), lightsource=None)
        norm = mcolors.Normalize(vmin= -dynamic_range, vmax=0)
        cmap = plt.cm.ScalarMappable(cmap = plt.cm.viridis, norm = norm)
        if colorbar:
            cb = plt.colorbar(cmap, ax = ax, cax=ax.inset_axes([0.95, 0.1, 0.05, 0.8]), label = r'dB')
        return surf
    else:
        print('not implemented yet')
    return fig, ax

def interp_array(N1):  # add interpolated rows and columns to array
    N2 = np.empty([int(N1.shape[0]), int(2*N1.shape[1] - 1)])  # insert interpolated columns
    N2[:, 0] = N1[:, 0]  # original column
    for k in range(N1.shape[1] - 1):  # loop through columns
        N2[:, 2*k+1] = np.mean(N1[:, [k, k + 1]], axis=1)  # interpolated column
        N2[:, 2*k+2] = N1[:, k+1]  # original column
    N3 = np.empty([int(2*N2.shape[0]-1), int(N2.shape[1])])  # insert interpolated columns
    N3[0] = N2[0]  # original row
    for k in range(N2.shape[0] - 1):  # loop through rows
        N3[2*k+1] = np.mean(N2[[k, k + 1]], axis=0)  # interpolated row
        N3[2*k+2] = N2[k+1]  # original row
    return N3
