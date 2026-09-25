import matplotlib.pyplot as plt
import numpy as np

# 1. Spatial Grid Setup (Radial cross-section outward from core boundary)
r = np.linspace(1.0, 5.0, 500)
r_core = 1.0

# Solitonic field gradient magnitude squared (|grad Psi_core|^2)
psi_grad_sq = 12.0 / (1.0 + 2.0 * (r - r_core) ** 2)

# 2. Polygonal Defect Density Distributions (rho_k)
# Triangles (k=3): High-stress point-load sinks peaking right at the core interface
rho_3 = 3.0 * np.exp(-((r - r_core) ** 2) / 0.04)

# Squares (k=4): Moderate shear sinks peaking slightly outward
rho_4 = 2.2 * np.exp(-((r - (r_core + 0.25)) ** 2) / 0.08)

# Pentagons (k=5): Broad curvature annulus forming the 12-disclination closure shell
rho_5 = 3.5 * np.exp(-((r - (r_core + 0.7)) ** 2) / 0.25)

# 3. Effective Topological Damping Resistivity (eta_eff)
eta_0 = 0.02  # Baseline background substrate resistance
xi_3, xi_4 = 0.45, 0.25  # Coupling coefficients for triangles and squares
eta_eff = eta_0 + xi_3 * rho_3 + xi_4 * rho_4

# 4. Cross-Helicity Current Magnitude (J_cross) driven by variable magnetic charge u_g
u_g = 1.0 + 0.15 * psi_grad_sq
j_cross_mag = u_g * np.sqrt(psi_grad_sq)

# 5. Energy Dissipation Rate Density (dE/dt profile)
dissipation_density = eta_eff * (j_cross_mag ** 2)

# --- Visualization Layout ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Plot Polygon Densities
ax1.plot(r, rho_3, label="Triangles ($k=3$, $Q=3$)", color="#d62728", lw=2)
ax1.plot(r, rho_4, label="Squares ($k=4$, $Q=2$)", color="#ff7f0e", lw=2)
ax1.plot(r, rho_5, label="Pentagons ($k=5$, $Q=1$)", color="#2ca02c", lw=2)
ax1.set_title("Polygonal Defect Density Profile", fontsize=12, fontweight="bold")
ax1.set_xlabel("Radial Distance $r$ (Core Units)")
ax1.set_ylabel("Local Density $\\rho_k(r)$")
ax1.legend(frameon=True)
ax1.grid(True, linestyle="--", alpha=0.6)

# Plot Energy Dissipation / Damping Rate
ax2.plot(
    r,
    dissipation_density,
    label="Dissipation Density ($dE/dt$)",
    color="#9467bd",
    lw=2.5,
)
ax2.fill_between(r, 0, dissipation_density, color="#9467bd", alpha=0.15)
ax2.set_title(
    "Ergoregion Superradiant Damping Rate", fontsize=12, fontweight="bold"
)
ax2.set_xlabel("Radial Distance $r$ (Core Units)")
ax2.set_ylabel("Energy Loss Rate Density")
ax2.legend(frameon=True)
ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()