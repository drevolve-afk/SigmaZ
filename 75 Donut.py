import numpy as np
from scipy.special import eval_jacobi, lpmv, factorial


def spherical_harmonic_stable(l, m, theta, phi):
    """
    Computes Y_l^m(theta, phi) directly using associated Legendre functions.
    Works across ALL SciPy versions.
    """
    abs_m = abs(m)
    # Normalization factor
    norm = np.sqrt(((2 * l + 1) / (4 * np.pi)) * (factorial(l - abs_m) / factorial(l + abs_m)))

    # Associated Legendre polynomial P_l^m(cos(theta))
    P_lm = lpmv(abs_m, l, np.cos(theta))

    # Complex phase term e^(i * m * phi)
    phase = np.exp(1j * m * phi)

    # Condon-Shortley phase for negative m
    if m < 0:
        return norm * P_lm * phase * ((-1) ** abs_m)
    return norm * P_lm * phase


def zernike_3d_radial(n, l, rho):
    if (n - l) % 2 != 0 or n < l:
        return np.zeros_like(rho)

    k = (n - l) // 2
    jacobi_poly = eval_jacobi(k, 0, l + 0.5, 2 * rho ** 2 - 1)
    return (rho ** l) * jacobi_poly


def zernike_3d_basis(n, l, m, rho, theta, phi):
    R_nl = zernike_3d_radial(n, l, rho)
    Y_lm = spherical_harmonic_stable(l, m, theta, phi)
    mask = rho <= 1.0
    return R_nl * Y_lm * mask


# --- Test ---
if __name__ == "__main__":
    N = 32
    x = np.linspace(-1, 1, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')

    RHO = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    THETA = np.arccos(np.divide(Z, RHO, out=np.zeros_like(Z), where=RHO != 0))
    PHI = np.arctan2(Y, X)

    Z_3_1_0 = zernike_3d_basis(n=3, l=1, m=0, rho=RHO, theta=THETA, phi=PHI)
    print("3D Zernike Mode shape:", Z_3_1_0.shape)