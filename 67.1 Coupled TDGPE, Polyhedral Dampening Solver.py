import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import SphericalVoronoi


class CoupledSphericalGPE:
    def __init__(self, n_theta=64, n_phi=128, R=1.0, g2=10.0, hbar=1.0, m=1.0):
        self.n_theta = n_theta
        self.n_phi = n_phi
        self.R = R
        self.g2 = g2
        self.hbar = hbar
        self.m = m

        # 1. Spherical Grid Setup
        self.theta = np.linspace(0.01, np.pi - 0.01, n_theta)  # Avoid poles
        self.phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        self.THETA, self.PHI = np.meshgrid(self.theta, self.phi, indexing='ij')

        # 2. Initial Wave Function (Slightly perturbed spherical ground state)
        # Uniform ground state with a Gaussian density perturbation
        n0 = 1.0
        perturbation = 0.3 * np.exp(-((self.THETA - np.pi / 2) ** 2 + (self.PHI - np.pi) ** 2) / 0.2)
        self.psi = np.sqrt(n0 + perturbation) * np.exp(1j * 0.1 * np.random.randn(n_theta, n_phi))

        # 3. Initialize Mesh for Polyhedral Dampening Mapping
        self.init_polyhedral_mesh(n_points=120)

    def init_polyhedral_mesh(self, n_points):
        """Generates a Fibonacci spherical mesh for Voronoi energy dampening lookup."""
        indices = np.arange(0, n_points, dtype=float) + 0.5
        phi = np.arccos(1 - 2 * indices / n_points)
        theta = np.pi * (1 + 5 ** 0.5) * indices

        x = np.cos(theta) * np.sin(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(phi)
        self.mesh_points = np.vstack((x, y, z)).T
        self.sv = SphericalVoronoi(self.mesh_points, radius=self.R)
        self.sv.sort_vertices_of_regions()

    def compute_laplace_beltrami(self, psi):
        """Computes Laplace-Beltrami operator Δ_g ψ on 2D Sphere."""
        dtheta = self.theta[1] - self.theta[0]
        dphi = self.phi[1] - self.phi[0]

        # Partial derivatives
        dpsi_dtheta = np.gradient(psi, dtheta, axis=0)
        d2psi_dphi2 = np.gradient(np.gradient(psi, dphi, axis=1), dphi, axis=1)

        # Sin(θ) weighting for θ-derivative
        sin_th = np.sin(self.THETA)
        flux_theta = sin_th * dpsi_dtheta
        d_flux_dtheta = np.gradient(flux_theta, dtheta, axis=0)

        laplacian = (1.0 / (self.R ** 2 * sin_th)) * d_flux_dtheta + (1.0 / (self.R ** 2 * sin_th ** 2)) * d2psi_dphi2
        return laplacian

    def compute_polyhedral_dampening_potential(self, energy_threshold=8.0):
        """
        Dynamically calculates V_damp(θ, φ) based on local interaction energy density.
        - High Local Density (E_local >= threshold) -> Hexagonal (N=6) -> V_damp = 0
        - Low Local Density (E_local < threshold)  -> Defect Dampening (N=5,4,3) -> V_damp > 0
        """
        local_energy = self.g2 * np.abs(self.psi) ** 2

        # Polygon defect order map: 6 = Hexagon, 5 = Pentagon, 4 = Square, 3 = Triangle
        defect_order = np.full_like(local_energy, 6, dtype=int)

        # Identify regions undergoing dampening
        dampened_mask = local_energy < energy_threshold

        # Assign lower polygon states to low-energy regions
        defect_order[local_energy < 0.4 * energy_threshold] = 3
        defect_order[(local_energy >= 0.4 * energy_threshold) & (local_energy < 0.7 * energy_threshold)] = 4
        defect_order[(local_energy >= 0.7 * energy_threshold) & dampened_mask] = 5

        # Potential penalty induced by curvature deficit (q = 6 - N)
        curvature_deficit = 6 - defect_order
        V_damp = 0.5 * curvature_deficit * (energy_threshold - local_energy) * dampened_mask

        return V_damp, defect_order

    def step(self, dt=0.005, energy_threshold=8.0):
        """Time-steps the coupled system using real-time GPE integration."""
        # 1. Calculate Polyhedral Dampening Potential
        V_damp, defect_order = self.compute_polyhedral_dampening_potential(energy_threshold)

        # 2. Total Non-Linear + Dampening Potential
        V_total = self.g2 * np.abs(self.psi) ** 2 + V_damp

        # 3. Kinetic Term (Laplace-Beltrami)
        lap_psi = self.compute_laplace_beltrami(self.psi)
        H_psi = - (self.hbar ** 2 / (2 * self.m)) * lap_psi + V_total * self.psi

        # 4. Real-time Step: ψ(t + dt) = ψ(t) - i (dt / ℏ) H ψ(t)
        self.psi -= 1j * (dt / self.hbar) * H_psi

        # 5. Norm Preservation (Particle number conservation)
        norm = np.sqrt(np.sum(np.abs(self.psi) ** 2 * np.sin(self.THETA)))
        self.psi /= (norm / np.sqrt(4 * np.pi))

        return V_damp, defect_order


# --- Execution & Visualization ---
solver = CoupledSphericalGPE(n_theta=64, n_phi=128, g2=10.0)

# Evolve for 100 time steps
for t_step in range(100):
    V_damp, defect_map = solver.step(dt=0.002, energy_threshold=9.0)

# Plot Results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# 1. Condensate Density |ψ|^2
im1 = ax1.imshow(np.abs(solver.psi) ** 2, extent=[0, 2 * np.pi, 0, np.pi], origin='lower', cmap='plasma')
ax1.set_title(r"Condensate Density $|\Psi(\Theta, \Phi)|^2$", fontsize=11)
ax1.set_xlabel(r"Azimuth $\Phi$")
ax1.set_ylabel(r"Polar Angle $\Theta$")
fig.colorbar(im1, ax=ax1, label="Density")

# 2. Dynamic Polyhedral Polygon Map
im2 = ax2.imshow(defect_map, extent=[0, 2 * np.pi, 0, np.pi], origin='lower', cmap='viridis', vmin=3, vmax=6)
ax2.set_title("Polyhedral Lattice State (6=Hexagon, 5=Pen, 4=Sq, 3=Tri)", fontsize=11)
ax2.set_xlabel(r"Azimuth $\Phi$")
ax2.set_ylabel(r"Polar Angle $\Theta$")
cbar2 = fig.colorbar(im2, ax=ax2, ticks=[3, 4, 5, 6])
cbar2.ax.set_yticklabels(['3 (Tri)', '4 (Sq)', '5 (Pen)', '6 (Hex)'])

plt.tight_layout()
plt.show()