import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


class ExotonEndotonLatticeSimulator:
    """
    Hartree-Fock-Bogoliubov / Gross-Pitaevskii Field Simulator for Trinary Defect Triads
    (Exoton-Isoton-Endoton) on a Hexagonal Supersolid Moiré Substrate.
    """

    def __init__(self, size=64):
        self.N = size

        # 1. 2D Spatial Domain Coordinate Grid
        x = np.linspace(-3.5, 3.5, self.N)
        y = np.linspace(-3.5, 3.5, self.N)
        self.X, self.Y = np.meshgrid(x, y)
        self.dx = x[1] - x[0]
        self.dt = 0.015  # Time step delta

        # Core topological healing length scale
        self.xi = 0.45

        # 2. Defect Triad Positions
        self.pos_exoton = np.array([-1.5, 0.5])  # +1g Magnetic Exoton (A)
        self.pos_endoton = np.array([1.5, -0.5])  # -1g Magnetic Endoton (B)
        self.pos_isoton = np.array([0.0, 1.5])  # ~0g Higgs Buffer Isoton (C)
        self.pos_trace = np.array([-0.5, -1.0])  # Localized Higgs fluctuation field

        # 3. Momentum / Kinematic Velocity Vectors
        self.vel_exoton = np.array([0.3, -0.3])
        self.vel_endoton = np.array([-0.3, 0.3])
        self.vel_isoton = np.array([0.1, -0.2])
        self.vel_trace = np.array([0.4, 0.4])

        # 4. Adaptive Pinning Center
        self.pos_well = np.array([0.0, 0.0])
        self.r_well = 0.35
        self.is_exoton_pinned = False
        self.is_endoton_pinned = False

        # 5. Model Couplings
        self.g_magnetic = 2.0
        self.g_elastic = 1.2
        self.lambda_elastic = 1.0
        self.g_buffer = 1.0
        self.g_moat = 0.4
        self.v_moire_amp = 0.75  # Moiré hexagonal lattice potential depth

        # 6. File I/O Initialization
        self.file_name = "exoton_lattice_network.h5"
        self._init_hdf5()

    def _init_hdf5(self):
        """Initializes empty datasets in HDF5 file with expandable dimensions."""
        with h5py.File(self.file_name, "w") as f:
            f.create_dataset("tau", shape=(0,), maxshape=(None,), dtype="f8")
            f.create_dataset("field_mu", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")

    def _compute_hexagonal_moire_potential(self):
        """Computes background 2D hexagonal substrate potential with C6 symmetry."""
        a = 1.2  # Substrate lattice constant
        k1 = np.array([1.0, 0.0]) * (2 * np.pi / a)
        k2 = np.array([0.5, np.sqrt(3) / 2]) * (2 * np.pi / a)
        k3 = np.array([-0.5, np.sqrt(3) / 2]) * (2 * np.pi / a)

        v_hex = (np.cos(k1[0] * self.X + k1[1] * self.Y) +
                 np.cos(k2[0] * self.X + k2[1] * self.Y) +
                 np.cos(k3[0] * self.X + k3[1] * self.Y))
        return self.v_moire_amp * v_hex

    def process_mechanics_and_captures(self):
        """Evaluates screened magnetic couplings, Higgs drag, and pinning well dynamics."""

        # --- A. Adaptive Pinning Capture Checks ---
        if not self.is_exoton_pinned and np.linalg.norm(self.pos_exoton - self.pos_well) <= self.r_well:
            self.is_exoton_pinned = True
            self.pos_exoton = self.pos_well.copy()
            self.vel_exoton = np.zeros(2)
            print("🚨 ADAPTIVE PINNING WELL EVENT: Exoton (+1g) captured at origin!")

        if not self.is_endoton_pinned and np.linalg.norm(self.pos_endoton - self.pos_well) <= self.r_well:
            self.is_endoton_pinned = True
            self.pos_endoton = self.pos_well.copy()
            self.vel_endoton = np.zeros(2)
            print("🚨 ADAPTIVE PINNING WELL EVENT: Endoton (-1g) captured at origin!")

        # --- B. Relational Separation Vectors ---
        r_EE = self.pos_endoton - self.pos_exoton
        r_ExI = self.pos_isoton - self.pos_exoton
        r_EnI = self.pos_isoton - self.pos_endoton

        d_EE = max(np.linalg.norm(r_EE), 0.1)
        d_ExI = max(np.linalg.norm(r_ExI), 0.1)
        d_EnI = max(np.linalg.norm(r_EnI), 0.1)

        # --- C. Trace Higgs Drag ---
        d_trace_ex = max(np.linalg.norm(self.pos_trace - self.pos_exoton), 0.1)
        higgs_drag_factor = 1.0 + (0.5 / (d_trace_ex ** 2)) if d_trace_ex < 1.0 else 1.0

        # --- D. Force Accumulation ---
        f_magnetic = (self.g_magnetic / d_EE) * (r_EE / d_EE)
        f_elastic = (self.g_elastic * np.exp(-d_EE / self.lambda_elastic) / d_EE) * (r_EE / d_EE)
        f_dipole = f_magnetic + f_elastic

        f_ExI = -(self.g_buffer / (d_ExI ** 3)) * (r_ExI / d_ExI)
        f_EnI = -(self.g_buffer / (d_EnI ** 3)) * (r_EnI / d_EnI)

        acc_exoton = (
                                 f_dipole + f_ExI - self.g_moat * self.pos_exoton) / higgs_drag_factor if not self.is_exoton_pinned else np.zeros(
            2)
        acc_endoton = (-f_dipole + f_EnI - self.g_moat * self.pos_endoton) if not self.is_endoton_pinned else np.zeros(
            2)
        acc_isoton = -f_ExI - f_EnI - self.g_moat * self.pos_isoton

        dipole_center = (self.pos_exoton + self.pos_endoton) / 2.0
        acc_trace = 0.6 * (dipole_center - self.pos_trace)

        # --- E. Symplectic Velocity & Position Integration ---
        self.vel_exoton += acc_exoton * self.dt
        self.vel_endoton += acc_endoton * self.dt
        self.vel_isoton += acc_isoton * self.dt
        self.vel_trace += acc_trace * self.dt

        self.pos_exoton += self.vel_exoton * self.dt
        self.pos_endoton += self.vel_endoton * self.dt
        self.pos_isoton += self.vel_isoton * self.dt
        self.pos_trace += self.vel_trace * self.dt

    def compute_continuous_order_parameter(self):
        """
        Synthesizes defect field order parameter profiles via continuous Gaussian
        and Gross-Pitaevskii core profiles.
        """
        # Distance maps
        r2_ex = (self.X - self.pos_exoton[0]) ** 2 + (self.Y - self.pos_exoton[1]) ** 2
        r2_en = (self.X - self.pos_endoton[0]) ** 2 + (self.Y - self.pos_endoton[1]) ** 2
        r2_is = (self.X - self.pos_isoton[0]) ** 2 + (self.Y - self.pos_isoton[1]) ** 2
        r2_tr = (self.X - self.pos_trace[0]) ** 2 + (self.Y - self.pos_trace[1]) ** 2
        r2_well = self.X ** 2 + self.Y ** 2

        # Exoton (+1 charge profile) and Endoton (-1 charge profile)
        psi_ex = 5.0 * np.exp(-r2_ex / (2 * self.xi ** 2))
        psi_en = -5.0 * np.exp(-r2_en / (2 * self.xi ** 2))

        # Isoton screening buffer (modulates surrounding core density)
        psi_is = np.exp(-r2_is / (2 * (1.5 * self.xi) ** 2))

        # Localized trace Higgs fluctuation
        psi_trace = 2.0 * np.exp(-r2_tr / (2 * (0.8 * self.xi) ** 2))

        # Pinning potential visual ring boundary
        psi_well = 1.5 * np.exp(-(np.sqrt(r2_well) - self.r_well) ** 2 / (2 * (0.05) ** 2))

        # Hexagonal Moiré Background
        v_moire = self._compute_hexagonal_moire_potential()

        # Full field synthesis: (Ex + En) screening by Isoton + Trace + Substrate
        field_mu = (psi_ex + psi_en) * (1.0 - 0.7 * psi_is) + psi_trace + psi_well + 0.3 * v_moire
        return field_mu

    def render_and_log_frame(self, frame_idx, h5_file_handle):
        """Steps physical mechanics and logs output matrix directly to HDF5 file handle."""
        self.process_mechanics_and_captures()
        field_mu = self.compute_continuous_order_parameter()

        # Stream frame to open HDF5 dataset
        tau_ds = h5_file_handle["tau"]
        mu_ds = h5_file_handle["field_mu"]

        curr_size = tau_ds.shape[0]
        tau_ds.resize((curr_size + 1,))
        mu_ds.resize((curr_size + 1, self.N, self.N))

        tau_ds[-1] = frame_idx * self.dt
        mu_ds[-1, :, :] = field_mu


def launch_lattice_viewer():
    """Renders 3D field evolution using a interactive frame slider."""
    with h5py.File("exoton_lattice_network.h5", "r") as f:
        mu_history = np.array(f["field_mu"])
        tau_history = np.array(f["tau"])

    num_frames, rows, cols = mu_history.shape
    x = np.linspace(-3.5, 3.5, cols)
    y = np.linspace(-3.5, 3.5, rows)
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    plt.subplots_adjust(bottom=0.2)

    surf = ax.plot_surface(X, Y, mu_history[0], cmap="coolwarm", edgecolor='none', alpha=0.9, vmin=-5.0, vmax=5.0)
    ax.set_title(f"Exoton-Endoton Lattice Field (Frame 0 | \u03c4 = 0.000)", fontsize=11)
    ax.set_zlim(-6.0, 6.0)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="Field Order Parameter \u03bc(\mathbf{r})")

    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03], facecolor='lightgoldenrodyellow')
    frame_slider = Slider(ax_slider, 'Timeline Frame', 0, num_frames - 1, valinit=0, valfmt='%d', valstep=1)

    def update_plot(val):
        nonlocal surf
        idx = int(frame_slider.val)
        surf.remove()
        surf = ax.plot_surface(X, Y, mu_history[idx], cmap="coolwarm", edgecolor='none', alpha=0.9, vmin=-5.0, vmax=5.0)
        ax.set_title(f"Exoton-Endoton Lattice Field (Frame {idx} | \u03c4 = {tau_history[idx]:.3f})", fontsize=11)
        fig.canvas.draw_idle()

    frame_slider.on_changed(update_plot)
    plt.show()


# --- Execution Execution Pipeline ---
if __name__ == "__main__":
    print("=== INITIALIZING EXOTON-ENDOTON HFB/GP LATTICE SOLVER ===")
    simulator = ExotonEndotonLatticeSimulator(size=64)

    print("\nSimulating topological defect dynamics and pinning trajectories...")

    # Open persistent handle to prevent repetitive file open/close cycles
    with h5py.File(simulator.file_name, "a") as f:
        for frame in range(140):
            simulator.render_and_log_frame(frame, f)

    print("\nSimulation complete. Dataset saved to 'exoton_lattice_network.h5'.")
    print("Booting 3D field visualizer...")
    launch_lattice_viewer()