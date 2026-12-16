import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class GrossPitaevskiiTunnelingSimulation:
    def __init__(self, N=512, L=20.0, dt=0.005, g=-1.5):
        self.N = N  # Spatial grid points
        self.L = L  # Spatial domain [-L/2, L/2]
        self.dt = dt  # Time step size
        self.g = g  # Non-linear coupling strength (g < 0 for bright soliton)

        # 1. Spatial Grid
        self.x = np.linspace(-L / 2, L / 2, N, endpoint=False)
        self.dx = self.x[1] - self.x[0]

        # 2. Model Constants & Parameters
        self.hbar_m = 1.0  # Dispersion parameter (\hbar / m)
        self.barrier_height = 8.0  # Potential barrier height V_0
        self.barrier_width = 0.4  # Barrier spatial thickness
        self.barrier_center = 0.0  # Barrier position

        # 3. Initial Soliton Parameters
        self.x0 = -5.0  # Initial packet position
        self.sigma0 = 0.8  # Initial spatial width
        self.k0 = 3.5  # Initial momentum / wavevector

        # Initialize Wave Function \Psi(x, 0)
        envelope = np.exp(-((self.x - self.x0) ** 2) / (4 * self.sigma0 ** 2))
        phase = np.exp(1j * self.k0 * self.x)
        self.Psi = envelope * phase

        # Normalize order parameter: \int |\Psi|^2 dx = 1
        norm = np.sqrt(np.sum(np.abs(self.Psi) ** 2) * self.dx)
        self.Psi /= norm

        # 4. Construct External Barrier Potential V(x)
        self.V_ext = self.barrier_height * np.exp(
            -((self.x - self.barrier_center) ** 2) / (2 * self.barrier_width ** 2))

        # 5. Precompute Kinetic Propagator in Fourier Space
        kx = np.fft.fftfreq(N, d=self.dx) * 2.0 * np.pi
        self.Kinetic_Op = np.exp(-1j * self.dt * self.hbar_m * (kx ** 2) / 2.0)

    def step_ssfm(self):
        """Evolves the non-linear GP wave packet by dt using Split-Step Fourier Method."""
        # Calculate local effective potential including Gross-Pitaevskii interaction term g*|\Psi|^2
        density = np.abs(self.Psi) ** 2
        V_eff = self.V_ext + self.g * density

        # 1. Half-step potential evolution (External + Non-linear interaction)
        self.Psi *= np.exp(-1j * 0.5 * self.dt * V_eff)

        # 2. Full-step kinetic dispersion in Fourier space
        Psi_k = np.fft.fft(self.Psi)
        Psi_k *= self.Kinetic_Op
        self.Psi = np.fft.ifft(Psi_k)

        # Re-evaluate effective potential with intermediate density field
        density = np.abs(self.Psi) ** 2
        V_eff = self.V_ext + self.g * density

        # 3. Half-step potential evolution
        self.Psi *= np.exp(-1j * 0.5 * self.dt * V_eff)

    def calculate_transmission(self):
        """Calculates reflection and transmission coefficients."""
        density = np.abs(self.Psi) ** 2
        reflected_mask = self.x < (self.barrier_center - self.barrier_width)
        transmitted_mask = self.x > (self.barrier_center + self.barrier_width)

        R = np.sum(density[reflected_mask]) * self.dx
        T = np.sum(density[transmitted_mask]) * self.dx
        return R, T


# --- Execution & Real-Time Visualization ---
if __name__ == "__main__":
    # g < 0 creates attractive self-focusing (bright soliton)
    # g > 0 creates repulsive self-interaction (dark/grey soliton behavior)
    sim = GrossPitaevskiiTunnelingSimulation(N=512, L=20.0, dt=0.005, g=-2.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.suptitle(f"Non-Linear Soliton Tunneling (Gross-Pitaevskii $g = {sim.g}$)", fontsize=12)

    # Upper Plot: Density & Effective Barrier
    line_density, = ax1.plot(sim.x, np.abs(sim.Psi) ** 2, 'b-', label=r"$|\Psi(x)|^2$ (Density)")
    line_veff, = ax1.plot(sim.x, sim.V_ext / np.max(sim.V_ext) * 0.5, 'r--',
                          label=r"$V_{\mathrm{ext}} + g|\Psi|^2$ (Effective Potential)")
    ax1.set_ylabel("Density / Potential")
    ax1.set_ylim(-0.4, 0.8)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Lower Plot: Real and Imaginary Wave Components
    line_real, = ax2.plot(sim.x, np.real(sim.Psi), 'g-', alpha=0.7, label=r"$\mathrm{Re}(\Psi)$")
    line_imag, = ax2.plot(sim.x, np.imag(sim.Psi), 'm-', alpha=0.7, label=r"$\mathrm{Im}(\Psi)$")
    ax2.set_xlabel("Spatial Coordinate $x$")
    ax2.set_ylabel("Field Amplitude")
    ax2.set_ylim(-1.0, 1.0)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    time_text = ax1.text(0.70, 0.78, '', transform=ax1.transAxes, fontsize=10,
                         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    t_tracker = [0.0]


    def update(frame):
        for _ in range(10):
            sim.step_ssfm()
            t_tracker[0] += sim.dt

        R, T = sim.calculate_transmission()
        density = np.abs(sim.Psi) ** 2
        V_eff = sim.V_ext + sim.g * density

        line_density.set_ydata(density)
        line_veff.set_ydata(V_eff / np.max(sim.V_ext) * 0.5)
        line_real.set_ydata(np.real(sim.Psi))
        line_imag.set_ydata(np.imag(sim.Psi))

        time_text.set_text(
            f"Time: {t_tracker[0]:.2f}\nInteraction $g$: {sim.g}\nReflected R: {R:.3f}\nTransmitted T: {T:.3f}")
        return line_density, line_veff, line_real, line_imag, time_text


    ani = FuncAnimation(fig, update, frames=300, interval=25, blit=True)
    plt.tight_layout()
    plt.show()
