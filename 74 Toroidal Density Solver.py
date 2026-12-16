import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# Set publication-quality figure aesthetics
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 15
})

# ==========================================
# 1. Grid Definition & Parameter Setup
# ==========================================
N = 250  # Grid resolution
x_vec = np.linspace(-3.0, 3.0, N)
z_vec = np.linspace(-3.0, 3.0, N)
X, Z = np.meshgrid(x_vec, z_vec)

# Model constants (in normalized sub-Planckian units)
R_torus = 1.5      # Torus major radius
r_core = 0.6       # Torus minor core radius
m_0 = 0.20         # Baseline continuum vacuum mass density
alpha_g = 1.0      # Self-energy penalty factor
beta_T = 0.8       # Topological coupling factor
gamma_P = 0.15     # Substrate pinning well depth
V_0 = 0.5          # Pinning potential intensity

# Toroidal coordinates in the x-z cross-section (y = 0 plane)
# Distance from the central toroidal core ring:
r_rho = np.sqrt((np.abs(X) - R_torus)**2 + Z**2)

# ==========================================
# 2. Vector Field & Topology Calculations
# ==========================================
# Emergent CP^1 gauge vector a(r) - azimuthal/twisting component
# Peaks around the core ring and decays outside
a_theta = (r_rho / (r_core**2 + r_rho**2)) * np.exp(-(r_rho / (2 * r_core))**2)

# Effective magnetic field B_ext(r) threading the torus core
B_ext_z = np.exp(-(r_rho / r_core)**2)

# Hopf topological density Q_Hopf(r) = a · b
Q_Hopf = (2.0 / (1.0 + r_rho**2)**3) * np.exp(-r_rho / r_core)

# Hexagonal substrate pinning well indicator (array of discrete wells)
# Model 7-point plaquette nodes centered near the toroidal core
pinning_indicator = np.zeros_like(X)
l_P = 0.5  # Substrate unit spacing
for dx in [-l_P, 0, l_P]:
    for dz in [-l_P, 0, l_P]:
        dist_well = np.sqrt((np.abs(X) - R_torus - dx)**2 + (Z - dz)**2)
        pinning_indicator += V_0 * np.exp(-(dist_well / 0.15)**2)

# ==========================================
# 3. Equilibrium Charge Tuning & Radon-Nikodym Derivative
# ==========================================
# Equilibrium variable magnetic charge: u_g*(r) = (beta_T / alpha_g) * (a · B_ext)
u_g_star = (beta_T / alpha_g) * (a_theta * B_ext_z)

# Radon-Nikodym mass density: d(mu_mass) / d(lambda)
# = m_0 + alpha_g * |u_g*|^2 + beta_T * Q_Hopf + gamma_P * V_pin
d_mu_d_lambda = (m_0
                 + alpha_g * (u_g_star**2)
                 + beta_T * Q_Hopf
                 + gamma_P * pinning_indicator)

# ==========================================
# 4. Visualization
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: Equilibrium Variable Magnetic Charge u_g*(r)
im1 = axes[0].contourf(X, Z, u_g_star, levels=50, cmap='plasma')
axes[0].contour(X, Z, r_rho, levels=[r_core], colors='white', linestyles='--', linewidths=1.2)
axes[0].set_title(r'Equilibrium Magnetic Charge $u_g^*(\mathbf{r})$')
axes[0].set_xlabel(r'$x / \ell_P$')
axes[0].set_ylabel(r'$z / \ell_P$')
axes[0].set_aspect('equal')
fig.colorbar(im1, ax=axes[0], label=r'$u_g^*(\mathbf{r}) = \frac{\beta_T}{\alpha_g} (\mathbf{a} \cdot \mathbf{B}_{\mathrm{ext}})$')

# Panel B: Radon-Nikodym Mass Density d(mu_mass)/d(lambda)
im2 = axes[1].contourf(X, Z, d_mu_d_lambda, levels=50, cmap='viridis')
axes[1].contour(X, Z, r_rho, levels=[r_core], colors='white', linestyles='--', linewidths=1.2)
axes[1].set_title(r'Radon-Nikodym Mass Density $\frac{d\mu_{\mathrm{mass}}}{d\lambda}(\mathbf{r})$')
axes[1].set_xlabel(r'$x / \ell_P$')
axes[1].set_ylabel(r'$z / \ell_P$')
axes[1].set_aspect('equal')
fig.colorbar(im2, ax=axes[1], label=r'$\frac{d\mu_{\mathrm{mass}}}{d\lambda}(\mathbf{r})$')

plt.suptitle(r'Cross-Sectional Structure of a 3D Toroidal Hopfion in the $\Sigma$-$Z$ Framework', y=0.98)
plt.tight_layout()
plt.show()

# ==========================================
# 5. Integrated Mass Measure Verification
# ==========================================
dx = x_vec[1] - x_vec[0]
dz = z_vec[1] - z_vec[0]
# Integrate over 2D slice and sweep azimuthally (2pi * R_torus) to estimate 3D total measure
integrated_2d_mass = np.sum(d_mu_d_lambda) * dx * dz
total_3d_mass_estimate = 2 * np.pi * R_torus * integrated_2d_mass

print("===============================================================")
print("          RADON-NIKODYM MASS MEASURE VERIFICATION              ")
print("===============================================================")
print(f"Max Local Radon-Nikodym Density : {np.max(d_mu_d_lambda):.4f}")
print(f"Max Self-Tuned Magnetic Charge  : {np.max(u_g_star):.4f}")
print(f"Integrated Total 3D Mass Measure: {total_3d_mass_estimate:.4f} (Arb. Units)")
print("===============================================================")