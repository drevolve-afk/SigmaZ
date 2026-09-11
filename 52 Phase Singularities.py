import numpy as np
import h5py

# --- Force Interactive GUI Backend ---
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


class UnifiedHFBLatticeEngine:
    def __init__(self, size=64):
        self.N = size

        # 1. Coordinate Grid Setup
        x = np.linspace(-4.0, 4.0, self.N)
        y = np.linspace(-4.0, 4.0, self.N)
        self.X, self.Y = np.meshgrid(x, y)
        self.dx = x[1] - x[0]

        # Adaptive Time-Stepping Setup
        self.dt_base = 0.02
        self.dt = self.dt_base
        self.tau = 0.0

        # 2. Particle Coordinate Trackers
        self.pos_exoton = np.array([-1.5, 0.5])  # +1g Magnetic Exoton
        self.pos_endoton = np.array([1.5, -0.5])  # -1g Magnetic Endoton
        self.pos_isoton = np.array([0.0, 1.2])  # ~0g Higgs Buffer Isoton

        self.vel_exoton = np.array([0.2, -0.2])
        self.vel_endoton = np.array([-0.2, 0.2])
        self.vel_isoton = np.array([0.05, -0.1])

        # 3. Target Adaptive Pinning Well
        self.pos_well = np.array([0.0, 0.0])
        self.r_well = 0.4
        self.is_ex_pinned = False
        self.is_en_pinned = False

        # 4. Physical Constants & HFB Coupling Constants
        self.g_magnetic = 2.5
        self.g_elastic = 1.5
        self.lambda_elastic = 0.8
        self.g_pairing = 4.5
        self.hbar_m = 0.5
        self.mu_chem = 1.2
        self.alpha_mix = 0.2

        # --- 1.1745 TeV Transition & Phase Unbinding Parameters ---
        self.E_crit_TeV = 1.1745
        self.alpha_GL = 1.0

        # Ground-State Boundary Damping Absorbing Mask (Sponge Layer)
        r_grid = np.sqrt(self.X ** 2 + self.Y ** 2)
        r_boundary = 3.2
        self.boundary_damping = np.exp(-np.maximum(0.0, r_grid - r_boundary) ** 2 / 0.25)

        # Complex order parameter Delta
        self.Delta = (0.5 + 0.0j) * np.ones((self.N, self.N), dtype=np.complex128)
        self.psi_isoton = np.zeros((self.N, self.N), dtype=np.complex128)

        self.rho = np.zeros((self.N, self.N))
        self.kappa = np.zeros((self.N, self.N), dtype=np.complex128)
        self.xi_heal = np.zeros((self.N, self.N))
        self.Q_H = 0.0
        self.vortex_cores = []  # List of (x, y, charge) tuples

        # Precompute Fourier Kernel & High-k Spectral Filter
        self.K_fft, self.spectral_filter = self._precompute_hartree_kernel_and_filter()

        # Define Contour Integration Path
        self.contour_idx = self._build_contour_loop(margin=12)

        # Initialize HDF5 Storage Archive
        self.file_name = r"unified_hfb_master.h5"
        with h5py.File(self.file_name, "w") as f:
            f.create_dataset("tau", shape=(0,), maxshape=(None,), dtype="f8")
            f.create_dataset("field_mu", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")
            f.create_dataset("gap_delta_abs", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")
            f.create_dataset("gap_phase", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")
            f.create_dataset("xi_healing", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")
            f.create_dataset("winding_Q", shape=(0,), maxshape=(None,), dtype="f8")
            f.create_dataset("num_vortices", shape=(0,), maxshape=(None,), dtype="i4")

    def _build_contour_loop(self, margin=12):
        i_min, i_max = margin, self.N - margin
        j_min, j_max = margin, self.N - margin

        loop = []
        for j in range(j_min, j_max):
            loop.append((i_min, j))
        for i in range(i_min, i_max):
            loop.append((i, j_max))
        for j in range(j_max, j_min, -1):
            loop.append((i_max, j))
        for i in range(i_max, i_min, -1):
            loop.append((i, j_min))

        return np.array(loop)

    def compute_topological_winding(self):
        angles = np.angle(self.Delta[self.contour_idx[:, 0], self.contour_idx[:, 1]])
        d_angles = np.diff(np.append(angles, angles[0]))
        d_angles_wrapped = d_angles - 2.0 * np.pi * np.floor((d_angles + np.pi) / (2.0 * np.pi))
        self.Q_H = np.sum(d_angles_wrapped) / (2.0 * np.pi)
        return self.Q_H

    def locate_vortex_cores(self):
        """Identifies topological vortex centers by calculating phase circulation per lattice plaquette."""
        theta = np.angle(self.Delta)
        self.vortex_cores = []

        # Loop through elementary grid plaquettes
        for i in range(1, self.N - 2):
            for j in range(1, self.N - 2):
                # Phase angles at the 4 plaquette corners
                p0 = theta[i, j]
                p1 = theta[i + 1, j]
                p2 = theta[i + 1, j + 1]
                p3 = theta[i, j + 1]

                # Wrapped phase differences around counter-clockwise loop
                d0 = p1 - p0 - 2.0 * np.pi * np.round((p1 - p0) / (2.0 * np.pi))
                d1 = p2 - p1 - 2.0 * np.pi * np.round((p2 - p1) / (2.0 * np.pi))
                d2 = p3 - p2 - 2.0 * np.pi * np.round((p3 - p2) / (2.0 * np.pi))
                d3 = p0 - p3 - 2.0 * np.pi * np.round((p0 - p3) / (2.0 * np.pi))

                circ = (d0 + d1 + d2 + d3) / (2.0 * np.pi)
                charge = np.round(circ)

                if np.abs(charge) > 0.5:
                    x_pos = self.X[i, j] + 0.5 * self.dx
                    y_pos = self.Y[i, j] + 0.5 * self.dx
                    self.vortex_cores.append((x_pos, y_pos, int(charge)))

        return self.vortex_cores

    def _precompute_hartree_kernel_and_filter(self):
        eps = self.dx
        R_soft = np.sqrt(self.X ** 2 + self.Y ** 2 + eps ** 2)

        V_r = (self.g_magnetic / R_soft) - (self.g_elastic * np.exp(-R_soft / self.lambda_elastic) / R_soft)

        R_max = 4.0
        V_edge = (self.g_magnetic / R_max) - (self.g_elastic * np.exp(-R_max / self.lambda_elastic) / R_max)
        V_r -= V_edge

        K_fft = np.fft.fft2(V_r)

        kx = np.fft.fftfreq(self.N)
        ky = np.fft.fftfreq(self.N)
        Kx, Ky = np.meshgrid(kx, ky)
        K_sq = Kx ** 2 + Ky ** 2
        spectral_filter = np.exp(-5.0 * K_sq)

        return K_fft, spectral_filter

    def compute_hartree_potential(self, rho_m):
        rho_k = np.fft.fft2(rho_m)
        V_H_k = rho_k * self.K_fft * self.spectral_filter
        return np.fft.ifft2(V_H_k).real

    def solve_hfb_and_healing_fields(self, V_H):
        kinetic_diag = 2.0 * self.hbar_m / (self.dx ** 2)
        xi_normal = kinetic_diag + V_H - self.mu_chem

        E_uv = np.sqrt(xi_normal ** 2 + np.abs(self.Delta) ** 2)
        E_uv[E_uv == 0] = 1e-5

        V_k_sq = 0.5 * (1.0 - (xi_normal / E_uv))
        U_k_V_k = 0.5 * (self.Delta / E_uv)

        rho_computed = 2.0 * V_k_sq
        self.rho = (1.0 - self.alpha_mix) * self.rho + self.alpha_mix * rho_computed

        kappa_computed = U_k_V_k
        self.kappa = (1.0 - self.alpha_mix) * self.kappa + self.alpha_mix * kappa_computed

        # Ginzburg-Landau Control Parameter a(E)
        a_E = self.alpha_GL * ((E_uv - self.E_crit_TeV) / self.E_crit_TeV)

        # Complex order parameter gradient relaxation
        dF_dDelta = a_E * self.Delta + 0.5 * (np.abs(self.Delta) ** 2) * self.Delta - self.g_pairing * self.kappa
        self.Delta -= self.dt * dF_dDelta

        # Ground-State Boundary Damping Sponge Mask
        self.Delta *= self.boundary_damping

        # Energy dissipation into Isoton channel
        unbinding_mask = (E_uv > self.E_crit_TeV).astype(float)
        self.psi_isoton += self.dt * unbinding_mask * self.Delta * 0.1
        self.psi_isoton *= 0.98

        delta_abs = np.abs(self.Delta)
        delta_clamped = np.sqrt(delta_abs ** 2 + 1e-2)
        self.xi_heal = np.sqrt(self.hbar_m / delta_clamped)

    def adapt_timestep(self):
        grad_y, grad_x = np.gradient(np.abs(self.Delta), self.dx)
        max_grad = np.max(np.hypot(grad_x, grad_y))

        target_dt = self.dt_base / (1.0 + 0.5 * max_grad)
        self.dt = np.clip(target_dt, 0.001, self.dt_base)

    def process_kinematics(self):
        if not self.is_ex_pinned and np.linalg.norm(self.pos_exoton - self.pos_well) <= self.r_well:
            self.is_ex_pinned = True
            self.pos_exoton = self.pos_well.copy()
            self.vel_exoton *= 0
        if not self.is_en_pinned and np.linalg.norm(self.pos_endoton - self.pos_well) <= self.r_well:
            self.is_en_pinned = True
            self.pos_endoton = self.pos_well.copy()
            self.vel_endoton *= 0

        r_vector = self.pos_endoton - self.pos_exoton
        d_val = np.max([np.linalg.norm(r_vector), 0.1])

        f_base = ((self.g_magnetic / d_val ** 2) + (self.g_elastic * np.exp(-d_val / self.lambda_elastic) / d_val)) * (
                r_vector / d_val
        )

        acc_ex = f_base if not self.is_ex_pinned else np.zeros(2)
        acc_en = -f_base if not self.is_en_pinned else np.zeros(2)

        self.vel_exoton += acc_ex * self.dt
        self.vel_endoton += acc_en * self.dt
        self.pos_exoton += self.vel_exoton * self.dt
        self.pos_endoton += self.vel_endoton * self.dt

    def run_frame(self, frame_idx):
        self.adapt_timestep()
        self.tau += self.dt
        self.process_kinematics()

        sigma = 0.35
        r_ex_sq = (self.X - self.pos_exoton[0]) ** 2 + (self.Y - self.pos_exoton[1]) ** 2
        r_en_sq = (self.X - self.pos_endoton[0]) ** 2 + (self.Y - self.pos_endoton[1]) ** 2

        g_ex = 5.0 * np.exp(-r_ex_sq / (2 * sigma ** 2))
        g_en = -5.0 * np.exp(-r_en_sq / (2 * sigma ** 2))
        rho_magnetic = g_ex + g_en

        V_H = self.compute_hartree_potential(rho_magnetic)
        self.solve_hfb_and_healing_fields(V_H)
        self.compute_topological_winding()
        self.locate_vortex_cores()

        M_Well = (((self.X) ** 2 + (self.Y) ** 2 <= self.r_well ** 2) & (
                (self.X) ** 2 + (self.Y) ** 2 >= (self.r_well - 0.04) ** 2
        )).astype(float) * 2.0
        field_mu = rho_magnetic + V_H * 0.1 + M_Well

        with h5py.File(self.file_name, "a") as f:
            f["tau"].resize((f["tau"].shape[0] + 1,))
            f["field_mu"].resize((f["field_mu"].shape[0] + 1, self.N, self.N))
            f["gap_delta_abs"].resize((f["gap_delta_abs"].shape[0] + 1, self.N, self.N))
            f["gap_phase"].resize((f["gap_phase"].shape[0] + 1, self.N, self.N))
            f["xi_healing"].resize((f["xi_healing"].shape[0] + 1, self.N, self.N))
            f["winding_Q"].resize((f["winding_Q"].shape[0] + 1,))
            f["num_vortices"].resize((f["num_vortices"].shape[0] + 1,))

            f["tau"][-1] = self.tau
            f["field_mu"][-1, :, :] = field_mu
            f["gap_delta_abs"][-1, :, :] = np.abs(self.Delta)
            f["gap_phase"][-1, :, :] = np.angle(self.Delta)
            f["xi_healing"][-1, :, :] = self.xi_heal
            f["winding_Q"][-1] = self.Q_H
            f["num_vortices"][-1] = len(self.vortex_cores)


def launch_master_viewer():
    with h5py.File("unified_hfb_master.h5", "r") as f:
        mu_hist = np.array(f["field_mu"])
        delta_abs_hist = np.array(f["gap_delta_abs"])
        phase_hist = np.array(f["gap_phase"])
        tau_hist = np.array(f["tau"])
        winding_hist = np.array(f["winding_Q"])
        vortex_count_hist = np.array(f["num_vortices"])

    fig = plt.figure(figsize=(8, 3))
    ax1 = fig.add_subplot(131, projection='3d')
    ax2 = fig.add_subplot(132, projection='3d')
    ax3 = fig.add_subplot(133)
    plt.subplots_adjust(bottom=0.25)

    x = np.linspace(-4.0, 4.0, mu_hist.shape[2])
    y = np.linspace(-4.0, 4.0, mu_hist.shape[1])
    X, Y = np.meshgrid(x, y)

    surf1 = [ax1.plot_surface(X, Y, mu_hist[0], cmap="coolwarm", edgecolor='none', alpha=0.85, vmin=-4.0, vmax=4.0)]
    ax1.set_title(r"Mean Field Landscape", fontsize=10)
    ax1.set_zlim(-6.0, 6.0)

    surf2 = [
        ax2.plot_surface(X, Y, delta_abs_hist[0], cmap="viridis", edgecolor='none', alpha=0.85, vmin=0.0, vmax=3.0)]
    ax2.set_title(r"Gap Amplitude $|\Delta(\mathbf{r})|$", fontsize=10)
    ax2.set_zlim(0.0, 4.0)

    pcm = [ax3.pcolormesh(X, Y, phase_hist[0], cmap="twilight", vmin=-np.pi, vmax=np.pi, shading='auto')]
    fig.colorbar(pcm[0], ax=ax3, label=r"Phase $\arg(\Delta)$ [rad]")

    margin = 12
    x_c = [x[margin], x[-margin], x[-margin], x[margin], x[margin]]
    y_c = [y[margin], y[margin], y[-margin], y[-margin], y[margin]]
    ax3.plot(x_c, y_c, 'w--', linewidth=1.5, label=r"Contour $\mathcal{C}$")

    vortex_scatter = [ax3.scatter([], [], c='cyan', marker='o', s=60, edgecolors='black', label="Vortex Cores")]

    ax3.set_title(
        rf"Phase Map $\arg(\Delta)$ ($\mathcal{{Q}}_H = {winding_hist[0]:.2f}$, $N_v = {vortex_count_hist[0]}$)",
        fontsize=10)
    ax3.set_aspect('equal')
    ax3.legend(loc="upper right", fontsize=8)

    ax_slider = plt.axes([0.25, 0.08, 0.5, 0.03], facecolor='lightgoldenrodyellow')
    frame_slider = Slider(ax_slider, 'HFB Clock Axis', 0, len(tau_hist) - 1, valinit=0, valfmt='%d', valstep=1)

    def update_plots(val):
        idx = int(frame_slider.val)
        surf1[0].remove()
        surf2[0].remove()

        surf1[0] = ax1.plot_surface(X, Y, mu_hist[idx], cmap="coolwarm", edgecolor='none', alpha=0.85, vmin=-4.0,
                                    vmax=4.0)
        surf2[0] = ax2.plot_surface(X, Y, delta_abs_hist[idx], cmap="viridis", edgecolor='none', alpha=0.85, vmin=0.0,
                                    vmax=3.0)

        pcm[0].set_array(phase_hist[idx].ravel())
        ax3.set_title(
            rf"Phase Map $\arg(\Delta)$ ($\mathcal{{Q}}_H = {winding_hist[idx]:.2f}$, $N_v = {vortex_count_hist[idx]}$)",
            fontsize=10)

        fig.suptitle(f"Unified HFB Space-Time Simulation (τ = {tau_hist[idx]:.3f})", fontsize=12)
        fig.canvas.draw_idle()

    frame_slider.on_changed(update_plots)
    plt.show()


if __name__ == "__main__":
    print("=== BOOTING UNIFIED HFB VORTEX LOCATOR MATRIX ===")
    engine = UnifiedHFBLatticeEngine()

    for frame in range(120):
        engine.run_frame(frame)
        if frame % 20 == 0:
            print(
                f" -> Frame {frame}/120 integrated successfully (τ = {engine.tau:.3f}, Q_H = {engine.Q_H:.3f}, Vortices = {len(engine.vortex_cores)}).")

    print("\n[SUCCESS] Matrix compiled. Spawning 3-panel visualization canvas...")
    launch_master_viewer()