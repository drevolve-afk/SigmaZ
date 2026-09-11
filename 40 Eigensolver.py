import numpy as np
from scipy.fft import fftn, ifftn
from scipy.sparse import csc_matrix, diags, kron, bmat, eye
from scipy.sparse.linalg import eigsh


class AndersonMixer:
    """
    Anderson Acceleration (Pulay Mixing) for accelerated SCF convergence.
    Minimizes residual history: R = x_out - x_in
    """

    def __init__(self, m_history=5, beta=0.25):
        self.m_history = m_history
        self.beta = beta
        self.x_hist = []
        self.r_hist = []

    def update(self, x_in, x_out):
        x_flat = x_in.ravel()
        r_flat = (x_out - x_in).ravel()

        self.x_hist.append(x_flat)
        self.r_hist.append(r_flat)

        if len(self.x_hist) > self.m_history:
            self.x_hist.pop(0)
            self.r_hist.pop(0)

        k = len(self.x_hist)
        if k == 1:
            x_next = x_flat + self.beta * r_flat
            return x_next.reshape(x_in.shape)

        R_mat = np.array(self.r_hist).T
        X_mat = np.array(self.x_hist).T

        delta_R = R_mat[:, 1:] - R_mat[:, :-1]
        r_k = R_mat[:, -1]

        try:
            gamma, _, _, _ = np.linalg.lstsq(delta_R, r_k, rcond=None)
        except np.linalg.LinAlgError:
            x_next = x_flat + self.beta * r_flat
            return x_next.reshape(x_in.shape)

        delta_X = X_mat[:, 1:] - X_mat[:, :-1]
        x_bar = X_mat[:, -1] - np.dot(delta_X, gamma)
        r_bar = R_mat[:, -1] - np.dot(delta_R, gamma)

        x_next = x_bar + self.beta * r_bar
        return x_next.reshape(x_in.shape)


class OTFPseudoSpectralBdGSolver:
    """
    3D BdG Self-Consistent Solver with OTF/PSF Non-Local Convolution,
    Grid-Calibrated Kernel Width Bounds, and Dynamic Zernike Phase Feedback.
    """

    def __init__(self, Nx=16, Ny=16, Nz=16, L=6.0, m=1.0, hbar=1.0):
        self.Nx, self.Ny, self.Nz = Nx, Ny, Nz
        self.N_tot = Nx * Ny * Nz
        self.L = L
        self.m = m
        self.hbar = hbar

        # Spatial grid definition
        self.dx = L / Nx
        x = np.linspace(-L / 2, L / 2, Nx, endpoint=False)
        y = np.linspace(-L / 2, L / 2, Ny, endpoint=False)
        z = np.linspace(-L / 2, L / 2, Nz, endpoint=False)
        self.X, self.Y, self.Z = np.meshgrid(x, y, z, indexing='ij')

        # Cylindrical coordinates for Zernike modal extraction
        self.Rho = np.sqrt(self.X ** 2 + self.Y ** 2)
        self.Phi = np.arctan2(self.Y, self.X)

        # Reciprocal grid (k-space)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=self.dx)
        kz = 2 * np.pi * np.fft.fftfreq(Nz, d=self.dx)
        self.KX, self.KY, self.KZ = np.meshgrid(kx, ky, kz, indexing='ij')
        self.K_sq = self.KX ** 2 + self.KY ** 2 + self.KZ ** 2

        # Sparse kinetic operator
        self.T_sparse = self._build_kinetic_operator()

    def _build_kinetic_operator(self):
        """Builds explicit sparse 3D kinetic energy operator (-hbar^2/(2m) * Laplacian)."""
        main = -2.0 * np.ones(self.Nx)
        off = np.ones(self.Nx - 1)
        T_1d = diags([off, main, off], [-1, 0, 1], shape=(self.Nx, self.Nx), format='csc')

        T_1d = T_1d.tolil()
        T_1d[0, -1] = 1.0
        T_1d[-1, 0] = 1.0
        T_1d = T_1d.tocsc()

        coeff = - (self.hbar ** 2) / (2.0 * self.m * self.dx ** 2)
        T_1d = coeff * T_1d

        I1d = eye(self.Nx, format='csc')
        T_3d = kron(T_1d, kron(I1d, I1d)) + kron(I1d, kron(T_1d, I1d)) + kron(I1d, kron(I1d, T_1d))
        return T_3d.tocsc()

    def extract_zernike_aberration(self, phase_field):
        """
        Extracts Zernike aberration amplitude |a_2^1|^2 from phase field errors.
        """
        rho_norm = np.clip(self.Rho / (self.L / 2.0), 0.0, 1.0)
        R_21 = 2.0 * rho_norm ** 2 - 1.0
        zernike_mode = R_21 * np.cos(self.Phi)

        # Inner product over localized disk domain
        a_21 = np.sum(phase_field * zernike_mode) * (self.dx ** 3) / (self.L ** 2)
        return float(np.abs(a_21) ** 2)

    def compute_bounded_otf_kernel(self, a_sq, lambda_zm=0.05):
        """
        Computes OTF(k) and applies the lower bound:
        sigma_PSF = max(dx, sqrt(2 * lambda_zm * a_sq))
        """
        sigma_calc = np.sqrt(2.0 * lambda_zm * a_sq)
        sigma_psf = np.maximum(self.dx, sigma_calc)  # Bounding constraint

        # Optical Transfer Function in k-space
        OTF_k = np.exp(-0.5 * (sigma_psf ** 2) * self.K_sq)
        return OTF_k, sigma_psf

    def apply_psf_convolution(self, field, OTF_k):
        """Applies PSF kernel filtering via 3D Fourier projection."""
        field_k = fftn(field)
        convolved_field = np.real(ifftn(OTF_k * field_k))
        return convolved_field

    def compute_effective_potential(self, M_eff, eta_T=0.2, mu=1.0, lam=0.1, Theta=0.05, eps_reg=1e-8):
        """Evaluates curvature and potential penalties on the PSF-convolved field M_eff."""
        M_fft = fftn(M_eff)
        dM_dx = np.real(ifftn(1j * self.KX * M_fft))
        dM_dy = np.real(ifftn(1j * self.KY * M_fft))
        dM_dz = np.real(ifftn(1j * self.KZ * M_fft))

        grad_M_sq = dM_dx ** 2 + dM_dy ** 2 + dM_dz ** 2
        denom = np.sqrt(grad_M_sq + eps_reg)

        div_x = np.real(ifftn(1j * self.KX * fftn(dM_dx / denom)))
        div_y = np.real(ifftn(1j * self.KY * fftn(dM_dy / denom)))
        div_z = np.real(ifftn(1j * self.KZ * fftn(dM_dz / denom)))
        F_curv = div_x + div_y + div_z

        grad_V = M_eff
        V_eff = (grad_V / (M_eff + eps_reg)) + (Theta / (M_eff ** 2 + eps_reg)) - (lam / (M_eff + eps_reg)) * F_curv

        rho_norm = np.clip(self.Rho / (self.L / 2.0), 0.0, 1.0)
        T_zernike = eta_T * (2.0 * rho_norm ** 2 - 1.0) * np.cos(self.Phi)
        V_pin = 0.5 * (self.X ** 2 + self.Y ** 2 + self.Z ** 2)

        V_local = V_pin - mu + T_zernike + 0.5 * V_eff
        return np.real(V_local)

    def build_explicit_bdg_matrix(self, V_diag, Delta_eff):
        """Assembles 2N x 2N Block BdG Matrix with convolved gap operator."""
        H_0 = self.T_sparse + diags(V_diag.ravel(), format='csc')
        Delta_diag = diags(np.real(Delta_eff.ravel()), format='csc')

        H_bdg = bmat([
            [H_0, Delta_diag],
            [Delta_diag, -H_0]
        ], format='csc')

        return H_bdg

    def safe_fermi_dirac(self, E, T_temp):
        x = np.clip(np.abs(E) / (T_temp + 1e-12), -500.0, 500.0)
        return 1.0 / (np.exp(x) + 1.0)

    def solve_self_consistent(self, g_pair=0.4, T_temp=0.05, n_modes=12, max_iter=60, tol=1e-5):
        M = np.ones((self.Nx, self.Ny, self.Nz)) * 0.8
        Delta = np.ones((self.Nx, self.Ny, self.Nz), dtype=np.complex128) * 0.2

        mixer = AndersonMixer(m_history=5, beta=0.25)

        print("Starting OTF-Convolved BdG Iterations with Dynamic Zernike Feedback...")
        print(f"Grid: {self.Nx}x{self.Ny}x{self.Nz} | DX: {self.dx:.4f} | Total Dim: {2 * self.N_tot}")
        print("-" * 75)

        for iteration in range(1, max_iter + 1):
            # Step 1: Dynamic Zernike Phase Feedback & OTF/PSF Construction
            phase_field = np.angle(Delta)
            a_sq = self.extract_zernike_aberration(phase_field)
            OTF_k, sigma_psf = self.compute_bounded_otf_kernel(a_sq)

            # Step 2: Apply PSF Convolution Filter
            M_eff = self.apply_psf_convolution(M, OTF_k)
            Delta_eff = self.apply_psf_convolution(np.real(Delta), OTF_k) + 1j * self.apply_psf_convolution(np.imag(Delta), OTF_k)

            # Step 3: Effective Potential & BdG Assembly
            V_diag = self.compute_effective_potential(M_eff)
            H_bdg = self.build_explicit_bdg_matrix(V_diag, Delta_eff)

            # Step 4: Shift-and-Invert ARPACK Eigensolver
            eigenvalues, eigenvectors = eigsh(
                H_bdg,
                k=n_modes,
                sigma=0.0,
                which='LM',
                tol=1e-6
            )

            rho_new = np.zeros_like(M)
            Delta_new = np.zeros_like(Delta)

            for n in range(n_modes):
                E_n = eigenvalues[n]
                f_n = self.safe_fermi_dirac(E_n, T_temp)

                u_vec = eigenvectors[:self.N_tot, n].reshape((self.Nx, self.Ny, self.Nz))
                v_vec = eigenvectors[self.N_tot:, n].reshape((self.Nx, self.Ny, self.Nz))

                rho_new += (np.abs(u_vec) ** 2 * f_n + np.abs(v_vec) ** 2 * (1.0 - f_n))
                Delta_new += -g_pair * u_vec * np.conj(v_vec) * (1.0 - 2.0 * f_n)

            M_new = np.sqrt(np.abs(rho_new))

            diff_M = np.linalg.norm(M_new - M) / np.linalg.norm(M)
            print(f"Iter {iteration:02d} | ||dM||/||M||: {diff_M:.6e} | |a_2^1|^2: {a_sq:.4e} | sigma_PSF: {sigma_psf:.4f}")

            if diff_M < tol:
                print("-" * 75)
                print(f"SUCCESS: Self-consistency achieved in {iteration} iterations.")
                return M_new, Delta_new, eigenvalues

            # Step 5: Anderson Acceleration Update
            state_in = np.concatenate([M.ravel(), np.real(Delta).ravel(), np.imag(Delta).ravel()])
            state_out = np.concatenate([M_new.ravel(), np.real(Delta_new).ravel(), np.imag(Delta_new).ravel()])

            state_next = mixer.update(state_in, state_out)

            s_len = self.N_tot
            M = np.abs(state_next[:s_len].reshape((self.Nx, self.Ny, self.Nz)))
            d_real = state_next[s_len:2 * s_len].reshape((self.Nx, self.Ny, self.Nz))
            d_imag = state_next[2 * s_len:].reshape((self.Nx, self.Ny, self.Nz))
            Delta = d_real + 1j * d_imag

        print("-" * 75)
        print("WARNING: Maximum iterations reached. Returning current state.")
        return M, Delta, eigenvalues


if __name__ == "__main__":
    solver = OTFPseudoSpectralBdGSolver(Nx=16, Ny=16, Nz=16, L=6.0)
    M_sol, Delta_sol, E_spectrum = solver.solve_self_consistent(max_iter=60, tol=1e-5)

    print("\n" + "=" * 55)
    print("  NAMBU-ZERNIKE QUASIPARTICLE SPECTRUM (E_n approx 0)  ")
    print("=" * 55)
    for idx, E_val in enumerate(np.sort(E_spectrum)):
        print(f" Mode {idx + 1:02d} : E_n = {E_val:+.8f}")
    print("=" * 55)