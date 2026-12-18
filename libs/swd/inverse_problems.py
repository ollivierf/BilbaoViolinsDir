
import numpy as np
def H_transpose(M):
    """ 
    Computes the Hermitian transpose of a matrix.
    Inputs :
    - M : array
    Outputs :
    - M's Hermitian transpose.
    """
    return np.conjugate(M.T)


def comp_Gram(M):
    """ 
    Computes the Hermitian transpose of a matrix.
    Inputs :
    - M : array
    Outputs :
    - M's Gram matrix.
    """
    return H_transpose(M)@M


def tikhonov_solution(y,H,lambda_reg = 0):
    """ 
    Computes the solution to a Tikhonov inversion problem.
    Inputs :
    - y : (Q,) array of observations,
    - H : (Q,P) array, sensing matrix,
    - lambda_reg : float, regularization coefficient (default : 0, no regularization).
    Outputs :
    - x : (P,) array, solution of the problem.
    """
    I = np.eye(H.shape[1])
    x = np.linalg.pinv(comp_Gram(H) + lambda_reg*I)@H_transpose(H)@y
    return x