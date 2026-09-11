import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.special import eval_jacobi


class NambuZernikeAndersonPhaseSpaceEngine:
    r"""
    Integrated Nambu-Zernike-Anderson Phase-Space Simulator.
    Calculates self-consistent Bogoliubov-de Gennes (BdG) order parameters
    using Zernike spectral decompositions and Anderson-Pulay acceleration.
    """

    def __init__(self, size=64, memory_depth=4, beta=0.5):
        self.N = size
        self.m_depth = memory_depth
        self.beta = beta

        # History buffers for Anderson-Pulay acceleration
        self.delta_in_hist = []
        self.res_hist = []

        # 1. Real-Space & Momentum Grid Setup
        x = np.linspace(-3.5, 3.5, self.N)
        y = np.linspace(-3.5, 3.5, self.N)
        self.X, self.Y = np.meshgrid(x, y)
        self.R = np.sqrt(self.X ** 2 + self.Y ** 2) / 3.5
        self.THETA = np.arctan2(self.Y, self.X)
        self.R[self.R > 1.0] = 1.0  # Normalize unit disk for Zernike basis

        # Momentum grid (k-space)
        kx = np.fft.fftfreq(self.N, d=(x[1] - x[0])) * 2 * np.pi
        ky = np.fft.fftfreq(self.N, d=(y[1] - y[0])) * 2 * np.pi
        self.KX, self.KY = np.meshgrid(kx, ky)

        # 2. Physics & Topological Parameters
        self.magic_angle = 1.08 * (np.pi / 180.0)  # Twist angle in radians
        self.xi = 0.45  # Healing length
        self.dt = 0.015  # Clock step
        self.file_name = "nambu_zernike_phase_space.h5"

        # 3. Initialize HDF5 Storage Architecture
        self._init_hdf5()

    def _init_hdf5(self):
        r"""Prepares HDF5 dataset for storing phase space iterations."""
        with h5py.File(self.file_name, "w") as f:
            f.create_dataset("tau", shape=(0,), maxshape=(None,), dtype="f8")
            f.create_dataset("gap_delta", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")

    def _zernike_radial(self, n, m, r):
        r"""Computes Radial Zernike Polynomial R_n^m(r)."""
        if (n - abs(m)) % 2 != 0:
            return np.zeros_like(r)

        k = (n - abs(m)) // 2
        val = eval_jacobi(k, abs(m), 0, 1 - 2 * r ** 2)
        return ((-1) ** k) * (r ** abs(m)) * val

    def compute_zernike_otf_filter(self, field_data, n_max=4):
        r"""
        Decomposes spatial field into Zernike modes (OTF) and reconstructs
        a phase-regularized order parameter field.
        """
        reconstructed_field = np.zeros_like(field_data)

        for n in range(n_max + 1):
            for m in range(-n, n + 1, 2):
                R_nm = self._zernike_radial(n, m, self.R)
                if m >= 0:
                    Z_nm = R_nm * np.cos(m * self.THETA)
                else:
                    Z_nm = R_nm * np.sin(-m * self.THETA)

                # Projection coefficient
                coeff = np.sum(field_data * Z_nm) / np.sum(Z_nm ** 2 + 1e-12)
                reconstructed_field += coeff * Z_nm

        return reconstructed_field

    def construct_nambu_bdg_hamiltonian(self, delta_gap):
        r"""
        Constructs the 2x2 Nambu-BdG matrix operator:
        H_BdG = [ h(k)       \Delta(r) ]
                [ \Delta*(r)   -h(k)   ]
        """
        # Single-particle kinetic dispersion + hexagonal Moiré potential
        h_k = 0.5 * (self.KX ** 2 + self.KY ** 2) - 1.2
        v_moire = 0.5 * (np.cos(self.KX * np.cos(self.magic_angle) + self.KY * np.sin(self.magic_angle)) +
                         np.cos(-self.KX * np.sin(self.magic_angle) + self.KY * np.cos(self.magic_angle)))

        kinetic_energy = h_k + v_moire

        # Nambu blocks
        H11 = kinetic_energy
        H22 = -kinetic_energy
        H12 = delta_gap
        H21 = np.conj(delta_gap)

        return H11, H22, H12, H21

    def solve_anderson_step(self, delta_in, frame_idx):
        r"""
        Applies multi-history Anderson-Pulay vector extrapolation
        to minimize residual norms and accelerate BdG gap convergence.
        """
        # Step A: Compute Nambu-BdG energy dispersion
        H11, H22, H12, H21 = self.construct_nambu_bdg_hamiltonian(delta_in)
        E_spectrum = np.sqrt(H11 ** 2 + np.abs(H12) ** 2)

        # Step B: Evaluate Gap Equation \Delta_out
        delta_out = 1.8 * (H12 / (2.0 * E_spectrum + 1e-8))

        # Step C: Pass through Zernike OTF Aberration Quenching Filter
        delta_filtered = self.compute_zernike_otf_filter(delta_out, n_max=3)

        # Step D: Compute Current Residual Field Vector
        res_current = delta_filtered - delta_in

        # Append to history buffers
        self.delta_in_hist.append(delta_in.flatten())
        self.res_hist.append(res_current.flatten())

        # Truncate memory length to m_depth
        if len(self.delta_in_hist) > self.m_depth + 1:
            self.delta_in_hist.pop(0)
            self.res_hist.pop(0)

        k = len(self.res_hist) - 1

        # Fallback to simple linear mixing for first iteration
        if k == 0:
            return delta_in + self.beta * res_current

        # Step E: Construct Pulay Matrix (Gram matrix of residual differences)
        R_mat = np.column_stack([self.res_hist[-1] - self.res_hist[i] for i in range(k)])
        D_mat = np.column_stack([self.delta_in_hist[-1] - self.delta_in_hist[i] for i in range(k)])

        # Step F: Solve Unconstrained Least Squares for Anderson Weights
        try:
            gamma, _, _, _ = np.linalg.lstsq(R_mat, self.res_hist[-1], rcond=1e-10)
        except np.linalg.LinAlgError:
            gamma = np.zeros(k)

        # Step G: Extrapolate Next-Iteration Gap Field
        delta_bar = self.delta_in_hist[-1] - np.dot(D_mat, gamma)
        res_bar = self.res_hist[-1] - np.dot(R_mat, gamma)

        delta_next = delta_bar + self.beta * res_bar
        return delta_next.reshape((self.N, self.N))

    def render_and_log_frame(self, frame_idx, h5_handle, current_gap):
        r"""Executes a single phase space step and appends the frame to HDF5."""
        next_gap = self.solve_anderson_step(current_gap, frame_idx)

        tau_ds = h5_handle["tau"]
        gap_ds = h5_handle["gap_delta"]

        curr_len = tau_ds.shape[0]
        tau_ds.resize((curr_len + 1,))
        gap_ds.resize((curr_len + 1, self.N, self.N))

        tau_ds[-1] = frame_idx * self.dt
        gap_ds[-1, :, :] = next_gap

        return next_gap


def launch_phase_space_viewer():
    r"""Renders the 3D phase-space order parameter field in an interactive window."""
    with h5py.File("nambu_zernike_phase_space.h5", "r") as f:
        gap_history = np.array(f["gap_delta"])
        tau_history = np.array(f["tau"])

    num_frames, rows, cols = gap_history.shape
    x = np.linspace(-3.5, 3.5, cols)
    y = np.linspace(-3.5, 3.5, rows)
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.2)

    surf = ax.plot_surface(X, Y, gap_history[0], cmap="viridis", edgecolor='none', alpha=0.9)
    ax.set_title(r"Nambu-BdG Phase-Space Gap $\Delta(r)$ (Frame 0 | $\tau$ = 0.000)", fontsize=11)
    ax.set_zlim(-3.0, 3.0)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=r"Order Parameter Gap $\Delta(r)$")

    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03], facecolor='lightgoldenrodyellow')
    frame_slider = Slider(ax_slider, 'Phase Step', 0, num_frames - 1, valinit=0, valfmt='%d', valstep=1)

    def update_plot(val):
        nonlocal surf
        idx = int(frame_slider.val)
        surf.remove()
        surf = ax.plot_surface(X, Y, gap_history[idx], cmap="viridis", edgecolor='none', alpha=0.9)
        ax.set_title(rf"Nambu-BdG Phase-Space Gap $\Delta(r)$ (Frame {idx} | $\tau$ = {tau_history[idx]:.3f})",
                     fontsize=11)
        fig.canvas.draw_idle()

    frame_slider.on_changed(update_plot)
    plt.show(block=True)


# --- Execution Pipeline ---
if __name__ == "__main__":
    print("=== INITIALIZING NAMBU-ZERNIKE-ANDERSON PHASE SPACE SOLVER ===")

    # Initialize engine with Anderson-Pulay acceleration
    engine = NambuZernikeAndersonPhaseSpaceEngine(size=64, memory_depth=4, beta=0.5)

    # Initial seed profile for the gap
    initial_gap = 2.0 * np.exp(-(engine.X ** 2 + engine.Y ** 2) / (2 * engine.xi ** 2))

    print("\nExecuting self-consistent field iterations across phase space...")
    curr_gap = initial_gap

    # Write frames to HDF5
    with h5py.File(engine.file_name, "a") as f:
        for frame in range(100):
            curr_gap = engine.render_and_log_frame(frame, f, curr_gap)

    print("\nPhase-space computation complete. Dataset saved to 'nambu_zernike_phase_space.h5'.")
    print("Launching interactive 3D phase-space viewer...")

    # Force Matplotlib interactive rendering
    plt.ion()
    launch_phase_space_viewer()