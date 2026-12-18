import numpy as np
import numpy.matlib as npm
import scipy.special as special

data_dir = __file__ + '/../geo_data/'

def import_coordinates(filepath, weightsflag = True,plot = False):
    """
    Imports the coordinates given by a .txt file (Columns X,Y,Z, weights)
    Inputs 
    - filepath : string giving the path to the .txt file that contains the position data
    - weightsflag : boolean (default : True), if True the sampling scheme weights are imported.
    Outputs
    - arraypos : array containing the positions given by the .txt
    - weights : Sampling scheme weights (only imported if weightsflag is True)
    """
    f = open(filepath, 'r')
    content = f.read().split('\n')
    f.close()

    # matrix initialization
    arraypos = np.zeros((len(content)-1,3), dtype = float)

    for ii in range(len(content)-1):
        content_line = content[ii].split()
        for jj in range(3):
            arraypos[ii,jj] = float(content_line[jj])

    if weightsflag == True:
        weights = np.empty(len(content)-1)
        for ii in range(len(content)-1):
            content_line = content[ii].split()
            weights[ii] = content_line[3]
        return arraypos, weights
    else:
        return arraypos
    
def align_pointclouds(XYZ_ref, XYZ_est, ind_to_align):
    """
    Align a point cloud with a reference one, using the described in the following communication :
    'A solution for the best rotation to relate two sets of vectors', Kabsch, Acta Cryst 1976.
    Inputs : 
    - XYZ_ref : (Nref,3) array, lines are reference points to align.
    - XYZ_est : (Nest,3) array, lines are positions to align (Nest>=Nref).
    - ind_to_align : (Nref,3) array, indices corresponding to the points in XYZ_est to align with XYZ_est.
    Outputs : 
    - XYZ_ref_centered : (Nref, 3) array, lines are centered positions of the reference points.
    - XYZ_est : : (Nest, 3) array, lines are centered positions of the aligned points.
    """
    # Start by centering point clouds
    center_ref = XYZ_ref.mean(axis = 0)
    XYZ_ref_centered = XYZ_ref - center_ref

    center_est = XYZ_est[ind_to_align,:].mean(axis = 0)
    XYZ_est_centered = XYZ_est - center_est

    # Compute covariance between point clouds
    S_ref_est = XYZ_est_centered[ind_to_align,:].T @ XYZ_ref_centered
    
    # Perform covariance's svd
    u, s, v = np.linalg.svd(S_ref_est)
    # find rotation's sign
    e = np.eye(3)
    e[-1, -1] = np.sign(s.prod())
    # compute Rotation matrix (adjust sign with e)
    rotation = (v.T @ e @ u.T).T
    # Perform rotation on centered cloud to align
    XYZ_est_aligned = XYZ_est_centered @rotation
    
    return XYZ_ref_centered, XYZ_est_aligned



# General function used to create a geometry
def create_geometry(geometry):
    """
    Creates standard geometries for different configurations (cube, and regular distributions on the sphere)
    Inputs :
    - geometry : string, type of geometry.
    Outputs : 
    - XYZmics : array, rows are microphone positions.
    """
    if geometry == 'cube': # cube-shaped sampling
        XYZmics = create_cuboid_array(L = 1,Nx = 7,Ny = 7,Nz = 7, center = np.array([0,0,0]))
    elif geometry == 'equal-angle' or 'gaussian': # spherical samplings
        XYZmics = create_spherical_geometry(distribution=geometry, N=7, Rarray=.8)
    elif geometry == 'boosted':
        XYZmics = create_spherical_geometry(distribution=geometry, N=7, Rarray=.8)
    else:
        raise NameError('This geometry is not implement here.')
    return XYZmics

# Planar and cuboid geometries

def create_planar_array(Lu = 1,Lv = 1, Nu = 10, Nv = 10,normal = 'z'):
    '''
    Creates a planar array of microphones.
    Inputs : 
    - Lu : float, extent of the array in direction u. Default : 1.
    - Lx : float, extent of the array in direction v perpendicular to u. Default : 1.
    - Nu : integer, number of points in direction u. Default : 10.
    - Nv : integer, number of points in direction v. Default : 10.
    - normal : str, normal to the plane in the X,Y,Z coordinate system. Default : 'z'.
    '''
    # First, create planar array in the u,v coordinate system
    u = np.linspace(-Lu/2, Lu/2, Nu) 
    v = np.linspace(-Lv/2, Lv/2, Nv) 
    n = np.array([0]) 
    U,V,N = np.meshgrid(u,v,n)
    U = U.reshape((Nu*Nv,1))
    V = V.reshape((Nu*Nv,1))
    N = N.reshape((Nu*Nv,1))
    # Rotate the array to make its normal coincide with the desired one
    if normal == 'x':
        XYZ = np.hstack((N,U,V))
    elif normal == 'y':
        XYZ = np.hstack((V,N,U))
    elif normal == 'z':
        XYZ = np.hstack((U,V,N))
    return XYZ

def create_cuboid_array(L = 1,Nx = 6,Ny = 6,Nz = 6):
    '''
    Creates an array whose microphones are located at the surface of a cube.
    Inputs : 
    - L : float, extent of the array. Default : 1.
    - Nx : integer, number of points in direction x. Default : 6.
    - Ny : integer, number of points in direction y. Default : 6.
    - Nz : integer, number of points in direction z. Default : 6.
    '''
    Nx_inside = Nx - 2
    Ny_inside = Ny - 2
    Nz_inside = Nz - 2
    XYZ_x_plus = create_planar_array(Lu =L,Lv = L - 2*L/(Nz-1), Nu = Ny, Nv = Nz_inside,normal = 'x') + np.array([L/2,0,0])
    XYZ_x_minus = create_planar_array(Lu =L,Lv = L - 2*L/(Nz-1), Nu = Ny, Nv = Nz_inside,normal = 'x') - np.array([L/2,0,0])
    XYZ_y_plus = create_planar_array(Lu =L- 2*L/(Nz-1),Lv = L - 2*L/(Nx-1), Nu = Nz_inside, Nv = Nx_inside,normal = 'y') + np.array([0,L/2,0])
    XYZ_y_minus = create_planar_array(Lu =L - 2*L/(Nz-1),Lv = L- 2*L/(Nx-1), Nu = Nz_inside, Nv = Nx_inside,normal = 'y') - np.array([0,L/2,0])
    XYZ_z_plus = create_planar_array(Lu =L,Lv = L, Nu = Nx, Nv = Ny,normal = 'z')  + np.array([0,0,L/2])
    XYZ_z_minus =  create_planar_array(Lu =L ,Lv = L , Nu = Nx, Nv = Ny,normal = 'z')  - np.array([0,0,L/2])

    XYZ = np.vstack((XYZ_x_minus, XYZ_x_plus, XYZ_y_minus, XYZ_y_plus,XYZ_z_minus,XYZ_z_plus))
    return XYZ

# Spherical geometries

def create_equal_angle_grid(N):
    '''
    Creates grid of angles equally-spaced in terms of azimuth and elevation angle, 
    as defined in Fundamentals of Spherical Array Processing, Rafaely, Springer, 2015.
    Inputs : 
    - N : integer, order of the grid.
    Outputs :
    - angles : array, grid of angles.
    - weights : array, spherical integration weights.
    '''
    theta = np.pi/(2*N+2)*(1/2+ np.arange(2*N+2)) # look directions, elevation (Eq. 3.4)
    phi = 2*np.pi/(2*N+2)*np.arange(2*N+2) # look directions, azimuth (Eq. 3.5)
    thetagrid = npm.repmat(theta,1,2*N+2).reshape(4*(N+1)**2,1)
    phigrid = npm.repmat(phi,2*N+2,1).transpose().reshape(4*(N+1)**2,1)
    angles = np.hstack((thetagrid, phigrid))
    coefs = (2*np.arange(N+1)+1)[np.newaxis,:]
    weights = 2*np.pi/(N+1)**2*np.sin(thetagrid)*np.sum(coefs*np.sin(coefs*thetagrid))
    return angles , weights

def create_equal_angle_boosted(N):
    '''
    Creates a boosted grid of angles equally-spaced in terms of azimuth and elevation angle, 
    as defined in Fundamentals of Spherical Array Processing, Rafaely, Springer, 2015.
    Boosted refers to sampling twice as much in the elevation direction.
    Inputs : 
    - N : integer, order of the grid.
    Outputs :
    - angles : array, grid of angles.
    '''
    theta = np.pi/(4*N+2)*(1/2+ np.arange(4*N+2)) 
    phi = 2*np.pi/(2*N+2)*np.arange(2*N+2) 
    thetagrid = npm.repmat(theta,1,2*N+2).reshape(len(theta)*len(phi),1)
    phigrid = npm.repmat(phi,4*N+2,1).transpose().reshape(len(theta)*len(phi),1)
    angles = np.hstack((thetagrid, phigrid))
    return angles 

def create_gaussian_grid(N):
    '''
    Creates Gaussian grid of angles, 
    as defined in Fundamentals of Spherical Array Processing, Rafaely, Springer, 2015.
    Inputs : 
    - N : integer, order of the grid.
    Outputs :
    - angles : array, grid of angles.
    - weights : array, spherical integration weights.
    '''
    theta = np.arccos(special.roots_legendre(n = N+1)[0]) # look directions, elevation (Eq. 3.20)
    phi = 2*np.pi/(2*N+2)*np.arange(2*N+2) # look directions, azimuth (Eq. 3.5)
    thetagrid = npm.repmat(theta,1,2*N+2).reshape(2*(N+1)**2,1)
    phigrid = npm.repmat(phi,N+1,1).transpose().reshape(2*(N+1)**2,1)
    angles = np.hstack((thetagrid,phigrid))
    weights = np.pi/(N+1)*2*(1-np.cos(thetagrid)**2)/((N+2)**2*special.eval_legendre(N+2,np.cos(thetagrid))**2)
    return angles, weights

def create_spherical_geometry(distribution, N, Rarray):
    '''
    General function to create a spherical array of microphones.
    Inputs :
    - distribution : string, type of distribution used.
    - N : integer : order of the grid (or number of points for the random grid).
    - Rarray : float, radius of the array.
    '''
    if distribution == 'equal-angle':
        angles,_ = create_equal_angle_grid(N = N)
    elif distribution == 'boosted':
        angles = create_equal_angle_boosted(N=N)
    elif distribution == 'gaussian':
        angles,_ = create_gaussian_grid(N=N)
    elif distribution == 'random':
        Q = N
        # Import an augmented array geometry
        augmentedarray_filename = "min_energy_6561pts.txt" # Name of the data file containing the positions 
                                                                # of the microphones (minimal energy distribution, data from https://web.maths.unsw.edu.au/~rsw/Sphere/Energy/index.html)
        # Import txt file
        augmentedarray_path = augmentedarray_filename

        # matrix initialization
        augmentedarray,_ = import_coordinates(data_dir + augmentedarray_path)
        augmentedarray = augmentedarray*Rarray
        # Randomly sub-sample the augmented array
        idx_subsampling = np.random.choice(6561, Q, replace=False)
        arraypos = augmentedarray[idx_subsampling,:]
        # Get the corresponding spherical angles
        sph_coords = cart2sph(arraypos)
        angles = sph_coords[:,1:]
    else:
        raise NameError('This sampling scheme is not implemented here.')
    XYZmics = sph2cart(angles, radius=Rarray)
    return XYZmics
    
# Conversion from cartesian coordinates to spherical coordinates 
def cart2sph(coords_cart):
    """
    Performs the cartesian to spherical coordinate transform
    Inputs
    - coords_cart : (P,3) array that contains the (x,y,z) coordinates of the P points.
    Outputs
    - coords_sph : (P,3) array that contains the radius (column 0)
                                            polar angles in [0,pi] (column 1), 
                                            azimuthal angles in [0,2 pi] (column 2)
                                            of the P points.
    """
    r = np.sqrt(coords_cart[:,0]**2 + coords_cart[:,1]**2 + coords_cart[:,2]**2) # radius
    theta = np.arccos(coords_cart[:,2]/r) # polar angle
    phi = np.zeros(coords_cart.shape[0]) # azimuth angle
    phi[coords_cart[:,0]>0] = np.arctan(coords_cart[coords_cart[:,0]>0,1]/coords_cart[coords_cart[:,0]>0,0])+ 2*np.pi # azimuth
    phi[coords_cart[:,0]<0] = np.pi+np.arctan(coords_cart[coords_cart[:,0]<0,1]/coords_cart[coords_cart[:,0]<0,0]) # azimuth
    coords_sph = np.hstack((r[:,np.newaxis], theta[:,np.newaxis], phi[:,np.newaxis]))
    return coords_sph

def sph2cart(angles,radius = 1):
    """ 
    Performs the spherical to cartesian transform
    Inputs 
    - angles_arrival : (P,2) array whose lines contain the elevation angles (in [0,pi]) and azimuthal angles (in [0,2 pi]) of the P points
    - radius : float or (P,) array that contains the radii of the P points (default : 1 for a unit-sphere geometry)
    Outputs 
    - coords_cart : (P,3) array that contains the (x,y,z) coordinates of the P points

    """
    theta = angles[:,0]
    phi = angles[:,1]

    if theta.ndim == 1:
        np.expand_dims(theta, axis = 0)
        np.expand_dims(phi, axis = 0)

    x = radius*np.sin(theta)*np.cos(phi)
    y = radius*np.sin(theta)*np.sin(phi)
    z = radius*np.cos(theta)

    if theta.ndim == 1:
        x = np.expand_dims(x, axis = 0)
        y = np.expand_dims(y, axis = 0)
        z = np.expand_dims(z, axis = 0)

    coords_cart = np.hstack((x.transpose(),y.transpose(),z.transpose()))

    return coords_cart
