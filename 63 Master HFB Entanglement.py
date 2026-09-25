import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


class SimulationEngineHarness:
    """
    Simulation engine managing C-symmetric defect dynamics, screened magnetic couplings,
    variable magnetic charge (+ug/-ug), and 6x6 Nambu-HFB virtual Z* entanglement evaluation.
    """

    def __init__(self, u_charge: float = 1.0):
        self.N = 64
        x = np.linspace(-3.5, 3.5, self.N)
        y = np.linspace(-3.5, 3.5, self.N)
        self.X, self.Y = np.meshgrid(x, y)

        # Variable Defect Charge & Physical Parameters
        self.u_charge = u_charge  # Variable magnetic charge parameter u
        self.psi_0 = 5.0  # Baseline core order parameter amplitude
        self.dt = 0.02
        self.xi = 0.45
        self.r_well = 0.3
        self.pos_well = np.array([0.0, 0.0])
        self.g_magnetic = 1.2
        self.g_elastic = 0.8
        self.lambda_elastic = 1.0
        self.g_buffer = 0.5
        self.g_moat = 0.1

        # HFB & Virtual Z* Entanglement Parameters
        self.m_Z = 91.187  # GeV
        self.m_H = 125.10  # GeV
        self.C_212_neg1 = -0.71  # ATLAS off-diagonal parameter
        self.C_222_neg2 = 0.08  # ATLAS off-diagonal parameter
        self.lambda_off = 0.35  # Normalized virtual decay scale
        self.k_val = 1.2  # Quasi-particle momentum

        # Real-time HFB Metrics
        self.current_E_N = 0.0
        self.current_min_eval = 0.0
        self.is_entangled = False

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

    def build_hfb_virtual_z_hamiltonian(self, r_val: float) -> np.ndarray:
        """Constructs the 6x6 Nambu-HFB block Hamiltonian coupling Z and virtual Z*."""
        delta_E = self.m_H - 2 * self.m_Z  # Energy deficit (~ -57.27 GeV)
        hbar_c = 0.1973  # GeV * fm
        T_Z = (hbar_c * self.k_val) ** 2 / (2 * self.m_Z)

        # On-shell (Z) and localized off-shell (Z*) single-particle terms
        h_Z = T_Z * np.eye(3)
        V_loc = 0.5 * self.m_Z * (r_val / self.lambda_off) ** 2
        h_Zstar = (T_Z + np.abs(delta_E) + V_loc) * np.eye(3)

        # Irreducible spherical tensor triad pairing matrix scaled by charge u
        M_triad = np.array([
            [0.0, 0.0, self.C_222_neg2],
            [0.0, self.C_212_neg1, 0.0],
            [self.C_222_neg2, 0.0, 0.0]
        ], dtype=complex)

        # Pairing field amplitude scales with variable charge u
        f_env = self.u_charge * np.exp(-r_val / self.lambda_off)
        Delta_phase = f_env * M_triad

        # 6x6 Nambu Assembly
        H_top = np.hstack([h_Z, Delta_phase])
        H_bot = np.hstack([Delta_phase.conj().T, -h_Zstar.conj()])
        return np.vstack([H_top, H_bot])

    def evaluate_hfb_entanglement(self, r_val: float, tol: float = 1e-7):
        """Extracts the 9x9 density matrix and runs the Peres-Horodecki PPT test."""
        H_HFB = self.build_hfb_virtual_z_hamiltonian(r_val)
        evals, evecs = np.linalg.eigh(H_HFB)

        pos_mask = evals > 0
        U = evecs[:3, pos_mask]
        V = evecs[3:, pos_mask]

        kappa = np.conj(V) @ U.T
        psi = kappa.flatten()
        norm_psi = np.linalg.norm(psi)

        if norm_psi < tol:
            self.current_E_N = 0.0
            self.current_min_eval = 0.0
            self.is_entangled = False
            return

        psi = psi / norm_psi
        rho_9x9 = np.outer(psi, np.conj(psi))

        # Partial transpose with respect to Z* subsystem
        rho_4d = rho_9x9.reshape(3, 3, 3, 3)
        rho_PT_4d = np.transpose(rho_4d, (0, 3, 2, 1))
        rho_PT = rho_PT_4d.reshape(9, 9)

        pt_evals = np.linalg.eigvalsh(rho_PT)
        self.current_min_eval = np.min(pt_evals)
        neg_evals = pt_evals[pt_evals < -tol]

        if len(neg_evals) > 0:
            self.current_E_N = float(np.log2(1.0 + 2.0 * np.sum(np.abs(neg_evals))))
            self.is_entangled = True
        else:
            self.current_E_N = 0.0
            self.is_entangled = False

    def _compute_hexagonal_moire_potential(self):
        return np.cos(1.5 * self.X) * np.sin(1.5 * self.Y)

    def process_mechanics_and_captures(self):
        """Evaluates screened magnetic couplings scaling with u^2 and Higgs drag."""

        # Adaptive Pinning Capture Checks
        if not self.is_exoton_pinned and np.linalg.norm(self.pos_exoton - self.pos_well) <= self.r_well:
            self.is_exoton_pinned = True
            self.pos_exoton = self.pos_well.copy()
            self.vel_exoton = np.zeros(2)
            print(f"🚨 ADAPTIVE PINNING WELL EVENT: Exoton (+{self.u_charge:.1f}g) captured at origin!")

        if not self.is_endoton_pinned and np.linalg.norm(self.pos_endoton - self.pos_well) <= self.r_well:
            self.is_endoton_pinned = True
            self.pos_endoton = self.pos_well.copy()
            self.vel_endoton = np.zeros(2)
            print(f"🚨 ADAPTIVE PINNING WELL EVENT: Endoton (-{self.u_charge:.1f}g) captured at origin!")

        # Relational Separation Vectors
        r_EE = self.pos_endoton - self.pos_exoton
        r_ExI = self.pos_isoton - self.pos_exoton
        r_EnI = self.pos_isoton - self.pos_endoton

        d_EE = max(np.linalg.norm(r_EE), 0.1)
        d_ExI = max(np.linalg.norm(r_ExI), 0.1)
        d_EnI = max(np.linalg.norm(r_EnI), 0.1)

        # Evaluate Real-Time HFB Entanglement Spectrum
        self.evaluate_hfb_entanglement(r_val=d_EE)

        # Force Accumulation (Magnetic coupling scales quadratically with charge u)
        f_magnetic = ((self.g_magnetic * (self.u_charge ** 2)) / d_EE) * (r_EE / d_EE)
        f_elastic = (self.g_elastic * np.exp(-d_EE / self.lambda_elastic) / d_EE) * (r_EE / d_EE)
        f_dipole = f_magnetic + f_elastic

        f_ExI = -(self.g_buffer / (d_ExI ** 3)) * (r_ExI / d_ExI)
        f_EnI = -(self.g_buffer / (d_EnI ** 3)) * (r_EnI / d_EnI)

        acc_exoton = (f_dipole + f_ExI - self.g_moat * self.pos_exoton) if not self.is_exoton_pinned else np.zeros(2)
        acc_endoton = (-f_dipole + f_EnI - self.g_moat * self.pos_endoton) if not self.is_endoton_pinned else np.zeros(
            2)
        acc_isoton = -f_ExI - f_EnI - self.g_moat * self.pos_isoton

        dipole_center = (self.pos_exoton + self.pos_endoton) / 2.0
        acc_trace = 0.6 * (dipole_center - self.pos_trace)

        # Integration
        self.vel_exoton += acc_exoton * self.dt
        self.vel_endoton += acc_endoton * self.dt
        self.vel_isoton += acc_isoton * self.dt
        self.vel_trace += acc_trace * self.dt

        self.pos_exoton += self.vel_exoton * self.dt
        self.pos_endoton += self.vel_endoton * self.dt
        self.pos_isoton += self.vel_isoton * self.dt
        self.pos_trace += self.vel_trace * self.dt

    def compute_continuous_order_parameter(self):
        """Synthesizes C-symmetric order parameter field profile scaling with u."""
        r2_ex = (self.X - self.pos_exoton[0]) ** 2 + (self.Y - self.pos_exoton[1]) ** 2
        r2_en = (self.X - self.pos_endoton[0]) ** 2 + (self.Y - self.pos_endoton[1]) ** 2
        r2_is = (self.X - self.pos_isoton[0]) ** 2 + (self.Y - self.pos_isoton[1]) ** 2
        r2_tr = (self.X - self.pos_trace[0]) ** 2 + (self.Y - self.pos_trace[1]) ** 2
        r2_well = self.X ** 2 + self.Y ** 2

        # Core profiles scale with variable charge u
        psi_ex = (self.u_charge * self.psi_0) * np.exp(-r2_ex / (2 * self.xi ** 2))
        psi_en = -(self.u_charge * self.psi_0) * np.exp(-r2_en / (2 * self.xi ** 2))

        psi_is = np.exp(-r2_is / (2 * (1.5 * self.xi) ** 2))
        psi_trace = 2.0 * np.exp(-r2_tr / (2 * (0.8 * self.xi) ** 2))
        psi_well = 1.5 * np.exp(-(np.sqrt(r2_well) - self.r_well) ** 2 / (2 * (0.05) ** 2))

        v_moire = self._compute_hexagonal_moire_potential()
        return psi_ex + psi_en + psi_trace + psi_well + 0.3 * v_moire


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
        v_limit = 5.5 * self.engine.u_charge
        self.ax2d.pcolormesh(
            self.engine.X, self.engine.Y, field_mu,
            cmap='seismic', vmin=-v_limit, vmax=v_limit, shading='gouraud'
        )

        # Trajectories with updated +ug / -ug labels
        u_str = f"{self.engine.u_charge:.1f}"
        self.ax2d.plot(hist_ex[:, 0], hist_ex[:, 1], color='crimson', linestyle='--', label=f'Exoton (+{u_str}g)')
        self.ax2d.plot(hist_en[:, 0], hist_en[:, 1], color='dodgerblue', linestyle='--', label=f'Endoton (-{u_str}g)')
        self.ax2d.plot(hist_is[:, 0], hist_is[:, 1], color='gold', linestyle=':', label='Isoton Buffer')

        # Markers
        self.ax2d.scatter(*self.engine.pos_exoton, color='red', edgecolors='white', s=120, zorder=5)
        self.ax2d.scatter(*self.engine.pos_endoton, color='blue', edgecolors='white', s=120, zorder=5)
        self.ax2d.scatter(*self.engine.pos_isoton, color='gold', edgecolors='black', s=90, zorder=5)
        self.ax2d.scatter(*self.engine.pos_well, color='black', marker='x', s=100, label='Pinning Well', zorder=5)

        pinning_circle = plt.Circle(self.engine.pos_well, self.engine.r_well, color='black', fill=False, linestyle=':')
        self.ax2d.add_patch(pinning_circle)

        # Status text
        status_text = f"Charge u: {self.engine.u_charge:.2f}\nPPT Entangled: {self.engine.is_entangled}\nE_N: {self.engine.current_E_N:.3f} ebits\nλ_min: {self.engine.current_min_eval:.3f}"
        self.ax2d.text(0.03, 0.03, status_text, transform=self.ax2d.transAxes,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.85), fontsize=9)

        self.ax2d.set_title(rf"Spatial Defect Map $\psi_\mu$ (Frame {frame_idx})", fontsize=11)
        self.ax2d.set_xlabel("X")
        self.ax2d.set_ylabel("Y")
        self.ax2d.set_aspect('equal')
        self.ax2d.legend(loc='upper right', fontsize=8)

        # 3D Surface
        self.ax3d.plot_surface(
            self.engine.X, self.engine.Y, field_mu,
            cmap='seismic', edgecolor='none', alpha=0.85, vmin=-v_limit, vmax=v_limit
        )

        self.ax3d.set_title(rf"C-Symmetric Potential ($u={u_str}$) | HFB $E_N = {self.engine.current_E_N:.3f}$",
                            fontsize=11)
        self.ax3d.set_zlim(-v_limit - 1.0, v_limit + 1.0)
        self.ax3d.set_xlabel("X")
        self.ax3d.set_ylabel("Y")
        self.ax3d.set_zlabel(r"Order Parameter $\psi_\mu$")
        self.ax3d.view_init(elev=35, azim=-45)

        plt.tight_layout()
        plt.draw()


if __name__ == "__main__":
    plt.ion()

    # Pass variable charge u (e.g., u = 1.2)
    engine = SimulationEngineHarness(u_charge=1.2)
    visualizer = OrderParameterVisualizer(engine)

    print("=== RUNNING CHARGE SYMMETRY HFB & VIRTUAL Z* ENTANGLEMENT SIMULATION ===")
    for frame in range(100):
        visualizer.update_frame(frame)
        plt.pause(0.01)

    plt.ioff()
    plt.show(block=True)