import numpy as np
import h5py
import matplotlib

# --- Force Interactive GUI Backend ---
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


class SigmaZ_GPEEngine:
    def __init__(self, size=64):
        self.N = size

        # 1. Coordinate Grid Setup (Sub-Planckian Continuum Domain)
        x = np.linspace(-4.0, 4.0, self.N)
        y = np.linspace(-4.0, 4.0, self.N)
        self.X, self.Y = np.meshgrid(x, y)
        self.dx = x[1] - x[0]
        self.dtau = 0.02  # Imaginary time step size

        # 2. SigmaZ Variable Magnetic Charge Parameters (+ug / -ug)
        self.u_g = 1.0  # Variable Magnetic Charge magnitude (ug)
        self.q_exoton = +self.u_g  # +ug Exoton magnetic charge
        self.q_endoton = -self.u_g  # -ug Endoton magnetic charge
        self.q_isoton = 0.0  # Neutral Isoton buffer charge

        # Energy threshold parameters (584.725 GeV rest mass scale)
        self.rest_mass_GeV = 584.725  # Exoton/Endoton threshold (1.169145 TeV / 2)

        # Particle Coordinate Trackers
        self.pos_exoton = np.array([-1.5, 0.5])  # +ug Magnetic Exoton
        self.pos_endoton = np.array([1.5, -0.5])  # -ug Magnetic Endoton
        self.pos_isoton = np.array([0.0, 1.2])  # Neutral Isoton Buffer

        self.vel_exoton = np.array([0.2, -0.2])
        self.vel_endoton = np.array([-0.2, 0.2])
        self.vel_isoton = np.array([0.05, -0.1])

        # 3. Target Adaptive Pinning Well
        self.pos_well = np.array([0.0, 0.0])
        self.r_well = 0.4
        self.is_ex_pinned = False
        self.is_en_pinned = False

        # 4. Physical Constants & SigmaZ Coupling Strengths
        self.g_magnetic = 2.5
        self.g_elastic = 1.5
        self.lambda_elastic = 0.8
        self.g_contact = 5.0  # GPE Local Condensate self-interaction strength
        self.hbar_m = 0.5  # Effective kinetic mass parameter (hbar^2 / 2m)
        self.mu_chem = 1.2  # Background normalization target

        # 5. Initialize Complex Wavefunction Ψ(r)
        self.Psi = np.ones((self.N, self.N), dtype=complex) * 0.5
        self.Psi += (np.random.rand(self.N, self.N) - 0.5) * 0.05

        # 6. Precompute Operators for Split-Step Propagation
        self.K_fft = self._precompute_hartree_kernel()
        self.Kinetic_Exp = self._precompute_kinetic_propagator()

        self.file_name = r"sigmaz_gpe_master.h5"
        with h5py.File(self.file_name, "w") as f:
            f.create_dataset("tau", shape=(0,), maxshape=(None,), dtype="f8")
            f.create_dataset("field_mu", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N), dtype="f8")
            f.create_dataset("condensate_density", shape=(0, self.N, self.N), maxshape=(None, self.N, self.N),
                             dtype="f8")

    def _precompute_hartree_kernel(self):
        """Precomputes SigmaZ field kernel V_eff(k) scaled by variable magnetic coupling u_g."""
        R_sq = self.X ** 2 + self.Y ** 2
        R = np.sqrt(R_sq)
        R[R == 0] = 1e-3

        # Scaled magnetic interaction based on variable charge u_g
        V_r = (self.g_magnetic * (self.u_g ** 2) / R) - (self.g_elastic * np.exp(-R / self.lambda_elastic) / R)

        # Boundary correction at horizon
        R_max = 4.0
        V_edge = (self.g_magnetic * (self.u_g ** 2) / R_max) - (
                    self.g_elastic * np.exp(-R_max / self.lambda_elastic) / R_max)
        V_r -= V_edge
        return np.fft.fft2(V_r)

    def _precompute_kinetic_propagator(self):
        """Precomputes the Imaginary-Time Kinetic evolution operator."""
        kx = np.fft.fftfreq(self.N, d=self.dx) * 2.0 * np.pi
        ky = np.fft.fftfreq(self.N, d=self.dx) * 2.0 * np.pi
        KX, KY = np.meshgrid(kx, ky)
        K2 = KX ** 2 + KY ** 2
        return np.exp(-self.dtau * self.hbar_m * K2)

    def set_variable_charge(self, new_ug):
        """Updates variable magnetic charge parameter u_g and recomputes field kernel."""
        self.u_g = new_ug
        self.q_exoton = +self.u_g
        self.q_endoton = -self.u_g
        self.K_fft = self._precompute_hartree_kernel()

    def compute_hartree_potential(self, rho_m):
        """Solves Poisson-elastic field equation using FFT."""
        rho_k = np.fft.fft2(rho_m)
        V_H_k = rho_k * self.K_fft
        return np.fft.ifft2(V_H_k).real

    def split_step_gpe_propagate(self, V_external):
        """Evolves the Gross-Pitaevskii equation via Split-Step Fourier Method (SSFM)."""
        # Step 1: Potential propagation (dtau/2)
        density = np.abs(self.Psi) ** 2
        V_total = V_external + self.g_contact * density
        self.Psi *= np.exp(-0.5 * self.dtau * V_total)

        # Step 2: Kinetic propagation (dtau)
        Psi_k = np.fft.fft2(self.Psi)
        Psi_k *= self.Kinetic_Exp
        self.Psi = np.fft.ifft2(Psi_k)

        # Step 3: Potential propagation (dtau/2)
        density = np.abs(self.Psi) ** 2
        V_total = V_external + self.g_contact * density
        self.Psi *= np.exp(-0.5 * self.dtau * V_total)

        # Step 4: Normalization
        norm = np.sqrt(np.sum(np.abs(self.Psi) ** 2) * self.dx ** 2)
        if norm > 1e-6:
            self.Psi /= norm
            self.Psi *= self.mu_chem

    def process_kinematics(self):
        """Updates particle dynamics within the Adaptive Well potential landscape."""
        # Check Adaptive Well pinning for Exoton (+ug)
        if not self.is_ex_pinned and np.linalg.norm(self.pos_exoton - self.pos_well) <= self.r_well:
            self.is_ex_pinned = True
            self.pos_exoton = self.pos_well.copy()
            self.vel_exoton *= 0.0

        # Check Adaptive Well pinning for Endoton (-ug)
        if not self.is_en_pinned and np.linalg.norm(self.pos_endoton - self.pos_well) <= self.r_well:
            self.is_en_pinned = True
            self.pos_endoton = self.pos_well.copy()
            self.vel_endoton *= 0.0

        # Step kinematics for unpinned particles
        if not self.is_ex_pinned:
            self.pos_exoton += self.vel_exoton * self.dtau
        if not self.is_en_pinned:
            self.pos_endoton += self.vel_endoton * self.dtau

        self.pos_isoton += self.vel_isoton * self.dtau

    def generate_external_potential(self):
        """Constructs external well potentials for particle locations."""
        V_ext = np.zeros((self.N, self.N))

        # Adaptive Well potential at origin
        R_well_sq = (self.X - self.pos_well[0]) ** 2 + (self.Y - self.pos_well[1]) ** 2
        V_ext -= 8.0 * np.exp(-R_well_sq / (2 * self.r_well ** 2))

        # Particle location Gaussian dip potentials
        for pos in [self.pos_exoton, self.pos_endoton, self.pos_isoton]:
            r2 = (self.X - pos[0]) ** 2 + (self.Y - pos[1]) ** 2
            V_ext -= 3.0 * np.exp(-r2 / 0.1)

        return V_ext


# --- Interactive GUI Execution Block ---
if __name__ == "__main__":
    engine = SigmaZ_GPEEngine(size=64)

    fig, ax = plt.subplots(figsize=(8, 7))
    plt.subplots_adjust(bottom=0.25)

    V_ext = engine.generate_external_potential()
    density = np.abs(engine.Psi) ** 2

    im = ax.imshow(density, extent=[-4, 4, -4, 4], origin='lower', cmap='plasma')
    plt.colorbar(im, ax=ax, label=r'Condensate Density $|\Psi|^2$')

    # Particle scatter overlays
    scat_ex = ax.scatter([engine.pos_exoton[0]], [engine.pos_exoton[1]], color='cyan', label=r'Exoton (+u_g)', s=60)
    scat_en = ax.scatter([engine.pos_endoton[0]], [engine.pos_endoton[1]], color='magenta', label=r'Endoton (-u_g)',
                         s=60)
    scat_is = ax.scatter([engine.pos_isoton[0]], [engine.pos_isoton[1]], color='yellow', label=r'Isoton (0u_g)', s=40)

    # Adaptive Well marking circle
    circle_well = plt.Circle(engine.pos_well, engine.r_well, color='white', fill=False, linestyle='--',
                             label='Adaptive Well')
    ax.add_patch(circle_well)

    ax.set_title(r'$\Sigma$Z Field Dynamics ($m_0 = 584.725$ GeV threshold)')
    ax.set_xlabel('X Dimension')
    ax.set_ylabel('Y Dimension')
    ax.legend(loc='upper right')

    # Slider for variable magnetic charge (ug)
    ax_ug = plt.axes([0.2, 0.1, 0.65, 0.03])
    slider_ug = Slider(ax_ug, r'Magnetic Charge $u_g$', 0.1, 5.0, valinit=engine.u_g)


    def update_ug(val):
        engine.set_variable_charge(val)


    slider_ug.on_changed(update_ug)


    # Simulation evolution loop
    def animate():
        for _ in range(5):
            V_ext = engine.generate_external_potential()
            engine.split_step_gpe_propagate(V_ext)
            engine.process_kinematics()

        im.set_data(np.abs(engine.Psi) ** 2)
        scat_ex.set_offsets([engine.pos_exoton])
        scat_en.set_offsets([engine.pos_endoton])
        scat_is.set_offsets([engine.pos_isoton])
        fig.canvas.draw_idle()


    # Connect animation timer
    timer = fig.canvas.new_timer(interval=50)
    timer.add_callback(animate)
    timer.start()

    plt.show()