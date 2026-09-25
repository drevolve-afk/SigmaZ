import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


class SimulationEngineHarness:
    """
    Simulation engine managing C-symmetric defect dynamics,
    screened magnetic couplings, and order parameter field construction.
    """

    def __init__(self):
        self.N = 64
        x = np.linspace(-3.5, 3.5, self.N)
        y = np.linspace(-3.5, 3.5, self.N)
        self.X, self.Y = np.meshgrid(x, y)

        # Physical & Topological Parameters
        self.dt = 0.02
        self.xi = 0.45
        self.r_well = 0.3
        self.pos_well = np.array([0.0, 0.0])
        self.g_magnetic = 1.2
        self.g_elastic = 0.8
        self.lambda_elastic = 1.0
        self.g_buffer = 0.5
        self.g_moat = 0.1

        # Particle Vectors
        self.pos_exoton = np.array([-1.2, 0.8])
        self.pos_endoton = np.array([1.2, -0.8])
        self.pos_isoton = np.array([0.2, 1.5])
        self.pos_trace = np.array([0.0, 0.0])

        self.vel_exoton = np.array([0.2, -0.1])
        self.vel_endoton = np.array([-0.2, 0.1])
        self.vel_isoton = np.array([0.0, -0.2])
        self.vel_trace = np.array([0.0, 0.0])

        self.is_exoton_pinned = False
        self.is_endoton_pinned = False

    def _compute_hexagonal_moire_potential(self):
        return np.cos(1.5 * self.X) * np.sin(1.5 * self.Y)

    def process_mechanics_and_captures(self):
        """Evaluates screened magnetic couplings, symmetric Higgs drag, and pinning well dynamics."""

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

        # --- C. Symmetric C-Symmetric Inertial Scale ---
        higgs_drag_factor = 1.0

        # --- D. Force Accumulation ---
        f_magnetic = (self.g_magnetic / d_EE) * (r_EE / d_EE)
        f_elastic = (self.g_elastic * np.exp(-d_EE / self.lambda_elastic) / d_EE) * (r_EE / d_EE)
        f_dipole = f_magnetic + f_elastic

        f_ExI = -(self.g_buffer / (d_ExI ** 3)) * (r_ExI / d_ExI)
        f_EnI = -(self.g_buffer / (d_EnI ** 3)) * (r_EnI / d_EnI)

        acc_exoton = (
                                 f_dipole + f_ExI - self.g_moat * self.pos_exoton) / higgs_drag_factor if not self.is_exoton_pinned else np.zeros(
            2)
        acc_endoton = (
                                  -f_dipole + f_EnI - self.g_moat * self.pos_endoton) / higgs_drag_factor if not self.is_endoton_pinned else np.zeros(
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
        Synthesizes C-symmetric defect field order parameter profiles where Exoton (+g)
        and Endoton (-g) possess identical core amplitudes and decay lengths.
        """
        # Distance maps
        r2_ex = (self.X - self.pos_exoton[0]) ** 2 + (self.Y - self.pos_exoton[1]) ** 2
        r2_en = (self.X - self.pos_endoton[0]) ** 2 + (self.Y - self.pos_endoton[1]) ** 2
        r2_is = (self.X - self.pos_isoton[0]) ** 2 + (self.Y - self.pos_isoton[1]) ** 2
        r2_tr = (self.X - self.pos_trace[0]) ** 2 + (self.Y - self.pos_trace[1]) ** 2
        r2_well = self.X ** 2 + self.Y ** 2

        # Exact Charge-Conjugate Core Profiles (+5.0 vs -5.0)
        psi_ex = 5.0 * np.exp(-r2_ex / (2 * self.xi ** 2))
        psi_en = -5.0 * np.exp(-r2_en / (2 * self.xi ** 2))

        # Symmetric Isoton screening buffer
        psi_is = np.exp(-r2_is / (2 * (1.5 * self.xi) ** 2))

        # Trace Higgs field and Pinning ring
        psi_trace = 2.0 * np.exp(-r2_tr / (2 * (0.8 * self.xi) ** 2))
        psi_well = 1.5 * np.exp(-(np.sqrt(r2_well) - self.r_well) ** 2 / (2 * (0.05) ** 2))

        # Hexagonal Moiré Background
        v_moire = self._compute_hexagonal_moire_potential()

        # C-Symmetric field linear superposition
        field_mu = psi_ex + psi_en + psi_trace + psi_well + 0.3 * v_moire
        return field_mu


class OrderParameterVisualizer:
    def __init__(self, simulation_engine):
        self.engine = simulation_engine

        self.fig = plt.figure(figsize=(16, 7), dpi=100)
        gs = GridSpec(1, 2, width_ratios=[1, 1.2], figure=self.fig)

        self.ax2d = self.fig.add_subplot(gs[0])
        self.ax3d = self.fig.add_subplot(gs[1], projection='3d')

        self.history_exoton = []
        self.history_endoton = []
        self.history_isoton = []

    def update_frame(self, frame_idx):
        self.engine.process_mechanics_and_captures()
        field_mu = self.engine.compute_continuous_order_parameter()

        self.history_exoton.append(self.engine.pos_exoton.copy())
        self.history_endoton.append(self.engine.pos_endoton.copy())
        self.history_isoton.append(self.engine.pos_isoton.copy())

        hist_ex = np.array(self.history_exoton)
        hist_en = np.array(self.history_endoton)
        hist_is = np.array(self.history_isoton)

        self.ax2d.clear()
        self.ax3d.clear()

        # 2D Spatial Heatmap
        self.ax2d.pcolormesh(
            self.engine.X, self.engine.Y, field_mu,
            cmap='seismic', vmin=-5.5, vmax=5.5, shading='gouraud'
        )

        # Trajectories
        self.ax2d.plot(hist_ex[:, 0], hist_ex[:, 1], color='crimson', linestyle='--', alpha=0.7, label='Exoton (+1g)')
        self.ax2d.plot(hist_en[:, 0], hist_en[:, 1], color='dodgerblue', linestyle='--', alpha=0.7,
                       label='Endoton (-1g)')
        self.ax2d.plot(hist_is[:, 0], hist_is[:, 1], color='gold', linestyle=':', alpha=0.8, label='Isoton Buffer')

        # Particle Markers
        self.ax2d.scatter(*self.engine.pos_exoton, color='red', edgecolors='white', s=120, zorder=5)
        self.ax2d.scatter(*self.engine.pos_endoton, color='blue', edgecolors='white', s=120, zorder=5)
        self.ax2d.scatter(*self.engine.pos_isoton, color='gold', edgecolors='black', s=90, zorder=5)
        self.ax2d.scatter(*self.engine.pos_well, color='black', marker='x', s=100, label='Pinning Well', zorder=5)

        pinning_circle = plt.Circle(self.engine.pos_well, self.engine.r_well, color='black', fill=False, linestyle=':')
        self.ax2d.add_patch(pinning_circle)

        self.ax2d.set_title(rf"Spatial Defect Map $\psi_\mu$ (Frame {frame_idx})", fontsize=11)
        self.ax2d.set_xlabel("X")
        self.ax2d.set_ylabel("Y")
        self.ax2d.set_aspect('equal')
        self.ax2d.legend(loc='upper right', fontsize=8)

        # 3D Surface
        self.ax3d.plot_surface(
            self.engine.X, self.engine.Y, field_mu,
            cmap='seismic', edgecolor='none', alpha=0.85, vmin=-5.5, vmax=5.5
        )

        self.ax3d.set_title(r"C-Symmetric Field Potential $\psi_\mu(x,y)$", fontsize=11)
        self.ax3d.set_zlim(-6.0, 6.0)
        self.ax3d.set_xlabel("X")
        self.ax3d.set_ylabel("Y")
        self.ax3d.set_zlabel(r"Order Parameter $\psi_\mu$")
        self.ax3d.view_init(elev=35, azim=-45)

        plt.tight_layout()
        plt.draw()


# --- Main Execution Pipeline ---
if __name__ == "__main__":
    plt.ion()

    engine = SimulationEngineHarness()
    visualizer = OrderParameterVisualizer(engine)

    print("=== RUNNING CHARGE SYMMETRY HFB SIMULATION ===")
    for frame in range(100):
        visualizer.update_frame(frame)
        plt.pause(0.01)

    plt.ioff()
    plt.show(block=True)