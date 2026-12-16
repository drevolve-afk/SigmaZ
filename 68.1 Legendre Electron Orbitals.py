import numpy as np
from scipy.special import eval_jacobi, lpmv, factorial
import matplotlib.pyplot as plt


def spherical_harmonic_stable(l, m, theta, phi):
    """
    Computes Y_l^m(theta, phi) directly using associated Legendre functions.
    Works reliably across ALL SciPy versions.
    """
    abs_m = abs(m)
    # Normalization factor
    norm = np.sqrt(((2 * l + 1) / (4 * np.pi)) * (factorial(l - abs_m) / factorial(l + abs_m)))

    # Associated Legendre polynomial P_l^m(cos(theta))
    P_lm = lpmv(abs_m, l, np.cos(theta))

    # Complex phase term e^(i * m * phi)
    phase = np.exp(1j * m * phi)

    # Condon-Shortley phase adjustment for negative m
    if m < 0:
        return norm * P_lm * phase * ((-1) ** abs_m)
    return norm * P_lm * phase


def zernike_3d_radial(n, l, rho):
    """Computes the 3D Zernike radial polynomial R_n^l(rho)."""
    if (n - l) % 2 != 0 or n < l:
        return np.zeros_like(rho)

    k = (n - l) // 2
    jacobi_poly = eval_jacobi(k, 0, l + 0.5, 2 * rho ** 2 - 1)
    return (rho ** l) * jacobi_poly


def zernike_3d_basis(n, l, m, rho, theta, phi):
    """Evaluates the 3D Zernike mode Z_{n,l}^m(rho, theta, phi)."""
    R_nl = zernike_3d_radial(n, l, rho)
    Y_lm = spherical_harmonic_stable(l, m, theta, phi)
    mask = rho <= 1.0
    return R_nl * Y_lm * mask


# --- Execution and Visual Plotting ---
if __name__ == "__main__":
    N = 64  # Increased grid resolution for visual clarity
    x = np.linspace(-1, 1, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')

    RHO = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    THETA = np.arccos(np.divide(Z, RHO, out=np.zeros_like(Z), where=RHO != 0))
    PHI = np.arctan2(Y, X)

    # 1. Generate 3D Zernike Mode: n=3, l=1, m=0
    Z_mode = zernike_3d_basis(n=3, l=1, m=0, rho=RHO, theta=THETA, phi=PHI)
    Z_real = np.real(Z_mode)

    print(f"Mode Z(n=3, l=1, m=0) evaluated on {N}x{N}x{N} grid.")
    print(f"Peak amplitude: {np.max(np.abs(Z_real)):.4f}")

    # 2. Render Cross-Section Slice (Y-Z plane at X=0)
    slice_index = N // 2
    yz_slice = Z_real[slice_index, :, :]

    fig, ax = plt.subplots(figsize=(7, 6))
    c = ax.imshow(
        yz_slice.T,
        extent=[-1, 1, -1, 1],
        origin='lower',
        cmap='seismic'
    )
    ax.set_title(r"3D Zernike Mode $Z_{3,1}^0$ Cross-Section ($y$-$z$ plane)", fontsize=12)
    ax.set_xlabel("$y$")
    ax.set_ylabel("$z$")
    fig.colorbar(c, ax=ax, label="Mode Amplitude")

    # Force window to render and show
    plt.tight_layout()
    plt.show()
    