import numpy as np
from numpy.fft import fftn, ifftn, fftfreq


class QMHDSolver:
    def __init__(self, N: int, L: float, dt: float, core_ratio: float = 0.4641):
        """
        Initializes the spectral QMHD solver on a periodic grid.

        Parameters:
        - N: Grid points per dimension (e.g., N=128)
        - L: Physical domain size
        - dt: Time-step size
        - core_ratio: Critical triad core ratio (r_core / d ~ 0.4641)
        """
        self.N = N
        self.L = L
        self.dt = dt
        self.core_ratio = core_ratio

        # Coordinate grids
        self.x = np.linspace(0, L, N, endpoint=False)
        self.y = np.linspace(0, L, N, endpoint=False)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing='ij')

        # Wavevector grid for spectral derivatives
        k_vals = 2.0 * np.pi * fftfreq(N, d=L / N)
        self.Kx, self.Ky = np.meshgrid(k_vals, k_vals, indexing='ij')
        self.K_sq = self.Kx ** 2 + self.Ky ** 2
        self.K_sq[0, 0] = 1e-12  # Avoid division by zero at k=0 mode

        # Precompute the PSF convolution kernel in Fourier space
        self.psf_kernel_k = self._compute_psf_kernel_k()

    def _compute_psf_kernel_k(self) -> np.ndarray:
        """
        Constructs the non-local Point Spread Function (PSF) filter kernel
        in Fourier space based on the core healing length xi ~ r_core.
        """
        # Characteristic healing length scale
        xi = self.core_ratio * (self.L / self.N)

        # Gaussian-exponential spatial filter representing substrate response
        R_sq = self.X ** 2 + self.Y ** 2
        psf_real = np.exp(-R_sq / (2.0 * xi ** 2))
        psf_real /= np.sum(psf_real)  # Normalize

        # Transform to Fourier space for O(N log N) convolutions
        return fftn(psf_real)

    def spectral_gradient(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes exact spectral gradients (del phi) using FFT."""
        field_k = fftn(field)
        grad_x = np.real(ifftn(1j * self.Kx * field_k))
        grad_y = np.real(ifftn(1j * self.Ky * field_k))
        return grad_x, grad_y

    def apply_psf_filter(self, field: np.ndarray) -> np.ndarray:
        """Applies the non-local PSF convolution kernel via Fourier space."""
        field_k = fftn(field)
        return np.real(ifftn(field_k * self.psf_kernel_k))

    def compute_quantum_pressure(self, rho: np.ndarray) -> np.ndarray:
        """
        Computes the non-local quantum pressure gradient tensor component P_Q
        derived from the trinary field amplitude variations:
        Q = -(hbar^2 / 4m) * (grad^2 sqrt(rho) / sqrt(rho))
        """
        sqrt_rho = np.sqrt(np.maximum(rho, 1e-9))

        # Laplacian of sqrt(rho) using spectral derivatives
        sqrt_rho_k = fftn(sqrt_rho)
        laplacian_sqrt_rho = np.real(ifftn(-self.K_sq * sqrt_rho_k))

        # Quantum potential / pressure term
        P_Q = - (laplacian_sqrt_rho / sqrt_rho)
        return self.apply_psf_filter(P_Q)

    def step_qmhd_evolution(self, psi_ex: np.ndarray, psi_end: np.ndarray,
                            B_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Executes a single time-evolution step for the trinary axion components
        and magnetic sheet tensor coupling under QMHD master equations.
        """
        # Total density of the exoton-endoton condensate
        rho = np.abs(psi_ex) ** 2 + np.abs(psi_end) ** 2

        # Compute quantum pressure correction
        P_Q = self.compute_quantum_pressure(rho)

        # Spectral derivatives of magnetic field (Rank-2 sheet divergence proxy)
        dB_dx, dB_dy = self.spectral_gradient(B_z)

        # Non-linear evolution update incorporating PSF filtering and quantum pressure
        dpsi_ex_dt = -1j * (-0.5 * fftn(ifftn(-self.K_sq * fftn(psi_ex)) + P_Q * psi_ex) + 0.1 * dB_dx)
        dpsi_end_dt = -1j * (-0.5 * fftn(ifftn(-self.K_sq * fftn(psi_end)) + P_Q * psi_end) - 0.1 * dB_dy)

        # Advance fields in time
        psi_ex_new = psi_ex + self.dt * np.real(ifftn(dpsi_ex_dt))
        psi_end_new = psi_end + self.dt * np.real(ifftn(dpsi_end_dt))

        return psi_ex_new, psi_end_new


# --- Example Execution Stub ---
if __name__ == "__main__":
    N_grid = 64
    solver = QMHDSolver(N=N_grid, L=10.0, dt=0.01)

    # Initialize mock trinary fields (Exoton and Endoton triads)
    psi_ex_init = np.exp(-((solver.X - 5) ** 2 + (solver.Y - 5) ** 2) / 2.0)
    psi_end_init = np.exp(-((solver.X - 5) ** 2 + (solver.Y - 5) ** 2) / 2.0)
    B_z_init = np.sin(solver.X) * np.cos(solver.Y)

    # Perform a single integration step
    psi_ex_next, psi_end_next = solver.step_qmhd_evolution(psi_ex_init, psi_end_init, B_z_init)
    print("QMHD spectral evolution step completed successfully. Max field amplitude:", np.max(np.abs(psi_ex_next)))