import numpy as np
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class SigmaZ_BinaryPulsarSoliton:
    def __init__(self, N=128, L=10.0, dt=0.01):
        self.N = N  # Grid resolution
        self.L = L  # Domain size [-L/2, L/2]
        self.dt = dt  # Time step size

        # 1. Spatial Coordinate Grid
        x = np.linspace(-L / 2, L / 2, N, endpoint=False)
        y = np.linspace(-L / 2, L / 2, N, endpoint=False)
        self.X, self.Y = np.meshgrid(x, y)
        self.dx = x[1] - x[0]

        # 2. Physical & Framework Constants
        self.hbar_m = 0.5  # Kinetic parameter (\hbar^2 / 2m)
        self.g_contact = 8.0  # Non-linear contact self-interaction
        self.u_g = 1.0  # Variable magnetic charge scaling
        self.m0_threshold = 584.725  # Exoton/Endoton rest mass scale (GeV)

        # 3. Binary Pulsar System Parameters
        self.orbital_radius = 2.5  # Separation radius from barycenter
        self.omega_orbit = 0.8  # Orbital angular frequency
        self.well_depth = 12.0  # Gravitational potential depth of pulsars
        self.well_sigma = 0.6  # Width of pulsar potential wells

        # 4. Soliton Core Initialization (Bright Soliton / Vortex Defect at Center)
        # Seeded as a localized Gaussian core with an angular phase winding (vortex charge l=1)
        R_sq = self.X ** 2 + self.Y ** 2
        Theta = np.arctan2(self.Y, self.X)

        soliton_amplitude = 2.5 * np.exp(-R_sq / (2 * 0.8 ** 2))
        self.Psi = soliton_amplitude * np.exp(1j * Theta)  # Topological phase winding

        # 5. Precompute Kinetic Propagator in Fourier Space
        kx = np.fft.fftfreq(N, d=self.dx) * 2.0 * np.pi
        ky = np.fft.fftfreq(N, d=self.dx) * 2.0 * np.pi
        KX, KY = np.meshgrid(kx, ky)
        self.K2 = KX ** 2 + KY ** 2
        self.Kinetic_Op = np.exp(-1j * self.dt * self.hbar_m * self.K2 / 2.0)

    def get_binary_potential(self, t):
        """Calculates the time-dependent double-well potential of the orbiting binary pulsar."""
        # Positions of Pulsar A and Pulsar B orbiting the barycenter (0,0)
        x_A = self.orbital_radius * np.cos(self.omega_orbit * t)
        y_A = self.orbital_radius * np.sin(self.omega_orbit * t)

        x_B = -x_A
        y_B = -y_A

        # Gaussian potential wells
        V_A = -self.well_depth * np.exp(-((self.X - x_A) ** 2 + (self.Y - y_A) ** 2) / (2 * self.well_sigma ** 2))
        V_B = -self.well_depth * np.exp(-((self.X - x_B) ** 2 + (self.Y - y_B) ** 2) / (2 * self.well_sigma ** 2))

        # Central adaptive pinning region stabilizing the soliton core
        V_pin = -3.0 * np.exp(-(self.X ** 2 + self.Y ** 2) / (2 * 0.4 ** 2))

        return V_A + V_B + V_pin

    def step_ssfm(self, t):
        """Evolves the field using the Split-Step Fourier Method (SSFM)."""
        V_ext = self.get_binary_potential(t)
        density = np.abs(self.Psi) ** 2
        V_eff = V_ext + self.g_contact * density

        # Half-step Potential Evolution
        self.Psi *= np.exp(-1j * 0.5 * self.dt * V_eff)

        # Full-step Kinetic Evolution (Fourier Space)
        Psi_k = np.fft.fft2(self.Psi)
        Psi_k *= self.Kinetic_Op
        self.Psi = np.fft.ifft2(Psi_k)

        # Half-step Potential Evolution
        density = np.abs(self.Psi) ** 2
        V_eff = V_ext + self.g_contact * density
        self.Psi *= np.exp(-1j * 0.5 * self.dt * V_eff)


# --- Real-Time Interactive Visualization ---
if __name__ == "__main__":
    sim = SigmaZ_BinaryPulsarSoliton(N=128, L=10.0, dt=0.01)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(r"$\Sigma$Z Framework: Soliton Core Dynamics in a Binary Pulsar System", fontsize=12)

    # Left Plot: Condensate Density |\Psi|^2
    density = np.abs(sim.Psi) ** 2
    im_dens = ax1.imshow(density, extent=[-5, 5, -5, 5], origin='lower', cmap='plasma', vmin=0, vmax=3.0)
    ax1.set_title(r"Soliton Core Density $|\Psi(\mathbf{r})|^2$")
    ax1.set_xlabel("X (Planck units)")
    ax1.set_ylabel("Y (Planck units)")
    fig.colorbar(im_dens, ax=ax1)

    # Right Plot: Effective Potential Landscape V_eff
    V_init = sim.get_binary_potential(0)
    im_pot = ax2.imshow(V_init, extent=[-5, 5, -5, 5], origin='lower', cmap='coolwarm', vmin=-15, vmax=5)
    ax2.set_title(r"Orbiting Pulsar Potential $V_{\mathrm{binary}}(\mathbf{r}, t)$")
    ax2.set_xlabel("X (Planck units)")
    ax2.set_ylabel("Y (Planck units)")
    fig.colorbar(im_pot, ax=ax2)

    t_frame = [0.0]


    def update(frame):
        # Run multiple sub-steps per frame for numerical stability
        for _ in range(5):
            sim.step_ssfm(t_frame[0])
            t_frame[0] += sim.dt

        dens_current = np.abs(sim.Psi) ** 2
        pot_current = sim.get_binary_potential(t_frame[0])

        im_dens.set_data(dens_current)
        im_pot.set_data(pot_current)

        return im_dens, im_pot


    ani = FuncAnimation(fig, update, frames=200, interval=30, blit=False)
    plt.tight_layout()
    plt.show()