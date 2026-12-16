import numpy as np
from scipy.special import eval_jacobi

# --- Version-Agnostic Spherical Harmonics Import ---
try:
    # Modern SciPy (1.14.0+)
    from scipy.special import spherical_harm_y


    def get_spherical_harm(l, m, theta, phi):
        return spherical_harm_y(l, m, theta, phi)
except ImportError:
    # Legacy SciPy (< 1.14.0)
    from scipy.special import spherical_harm


    def get_spherical_harm(l, m, theta, phi):
        # Legacy scipy ordering: spherical_harm(m, l, phi, theta)
        return spherical_harm(m, l, phi, theta)


def zernike_3d_radial(n, l, rho):
    """
    Computes the 3D Zernike radial polynomial R_n^l(rho)
    Condition: n >= l and (n - l) must be even.
    """
    if (n - l) % 2 != 0 or n < l:
        return np.zeros_like(rho)

    k = (n - l) // 2
    alpha = 0
    beta = l + 0.5

    # Jacobi polynomial evaluation on (2*rho^2 - 1)
    jacobi_poly = eval_jacobi(k, alpha, beta, 2 * rho ** 2 - 1)

    return (rho ** l) * jacobi_poly


def zernike_3d_basis(n, l, m, rho, theta, phi):
    """
    Evaluates 3D Zernike-Spherical function Z_{n,l}^m(rho, theta, phi)
    """
    R_nl = zernike_3d_radial(n, l, rho)
    Y_lm = get_spherical_harm(l, m, theta, phi)

    # Mask out points outside unit sphere (rho > 1)
    mask = rho <= 1.0
    return R_nl * Y_lm * mask


# --- Example Usage ---
if __name__ == "__main__":
    N = 32
    x = np.linspace(-1, 1, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')

    RHO = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    THETA = np.arccos(np.divide(Z, RHO, out=np.zeros_like(Z), where=RHO != 0))
    PHI = np.arctan2(Y, X)

    # Generate a 3D Zernike mode: n=3, l=1, m=0 (3p-like symmetry)
    Z_3_1_0 = zernike_3d_basis(n=3, l=1, m=0, rho=RHO, theta=THETA, phi=PHI)
    print("3D Zernike Mode Z(n=3, l=1, m=0) shape:", Z_3_1_0.shape)