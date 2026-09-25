import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =====================================================================
# 1. TUNING CONFIGURATION DIALS
# =====================================================================
CONFIG = {
    # Topological & Gauge Tuning
    "vortex_charge_m": 1,  # Phase winding charge around ring (m = 0, 1, 2, ...)
    "magnetic_flux": 0.25,  # Gauge flux per plaquette in units of 2π (Peierls phase)

    # Site Energy & Coupling Dials
    "center_potential": -1.5,  # Potential depth at central node (ε_center)
    "ring_potential": 0.0,  # Potential at 6 surrounding vertices (ε_ring)
    "J_center_ring": 1.0,  # Radial hopping amplitude (Center <-> Ring)
    "J_ring_ring": 0.6,  # Azimuthal hopping amplitude along the ring

    # Non-linear Interaction & Dissipation
    "nonlinearity_U": 0.8,  # Kerr self-focusing strength (U |ψ|² ψ)
    "dissipation_gamma": 0.05,  # Dissipative damping rate (energy relaxation to shell)

    # Simulation Time Grid
    "t_max": 25.0,  # Maximum integration time
    "t_eval_points": 300  # Output resolution
}


# =====================================================================
# 2. GEOMETRY & HAMILTONIAN MATRIX SETUP
# =====================================================================
def build_7point_plaquette():
    """Generates coordinates and spatial coupling matrices for C6 7-point cluster."""
    coords = np.zeros((7, 2))  # Index 0: Center; Indices 1..6: Hexagonal ring
    for k in range(6):
        angle = k * (np.pi / 3.0)
        coords[k + 1] = [np.cos(angle), np.sin(angle)]

    # On-site potential vector
    epsilon = np.zeros(7)
    epsilon[0] = CONFIG["center_potential"]
    epsilon[1:] = CONFIG["ring_potential"]

    # Complex Hopping Matrix H_0 (with Peierls phase shifts)
    H0 = np.zeros((7, 7), dtype=complex)

    # Radial coupling (Center <-> Ring)
    for k in range(1, 7):
        H0[0, k] = -CONFIG["J_center_ring"]
        H0[k, 0] = -CONFIG["J_center_ring"]

    # Azimuthal coupling with magnetic gauge phase
    phi_step = 2.0 * np.pi * CONFIG["magnetic_flux"] / 6.0
    for k in range(1, 7):
        next_k = 1 if k == 6 else k + 1
        phase = np.exp(1j * phi_step)
        H0[k, next_k] = -CONFIG["J_ring_ring"] * phase
        H0[next_k, k] = -CONFIG["J_ring_ring"] * np.conj(phase)

    return coords, epsilon, H0


# =====================================================================
# 3. NONLINEAR EQUATIONS OF MOTION (DNLS / GPE)
# =====================================================================
def get_initial_state():
    """Initializes amplitude with topological phase vortex m."""
    psi0 = np.zeros(7, dtype=complex)
    psi0[0] = 1.0 + 0.0j  # Central seed
    for k in range(1, 7):
        angle = (k - 1) * (np.pi / 3.0)
        phase = CONFIG["vortex_charge_m"] * angle
        psi0[k] = 0.8 * np.exp(1j * phase)
    return psi0 / np.linalg.norm(psi0)  # Normalize initial norm


def dpsi_dt(t, psi_flat, epsilon, H0):
    r"""Computes dynamic time evolution: i dψ/dt = (H0 + U|ψ|² - iγ)ψ."""
    psi = psi_flat[:7] + 1j * psi_flat[7:]

    # Linear kinetic + gauge terms
    linear_term = H0 @ psi + epsilon * psi
    # Kerr non-linearity
    nonlinear_term = CONFIG["nonlinearity_U"] * (np.abs(psi) ** 2) * psi
    # Phenomenological relaxation to lowest energy C6 shell
    dissipation = -1j * CONFIG["dissipation_gamma"] * psi

    rhs = -1j * (linear_term + nonlinear_term) + dissipation
    return np.concatenate([np.real(rhs), np.imag(rhs)])


# =====================================================================
# 4. EXECUTION AND VISUALIZATION
# =====================================================================
coords, epsilon, H0 = build_7point_plaquette()
psi0 = get_initial_state()
psi0_flat = np.concatenate([np.real(psi0), np.imag(psi0)])

t_span = (0.0, CONFIG["t_max"])
t_eval = np.linspace(0.0, CONFIG["t_max"], CONFIG["t_eval_points"])

sol = solve_ivp(dpsi_dt, t_span, psi0_flat, args=(epsilon, H0), t_eval=t_eval, method='RK45')
psi_t = sol.y[:7, :] + 1j * sol.y[7:, :]
energy_density = np.abs(psi_t) ** 2
phases = np.angle(psi_t)

# Plotting Steady-State Energy Distribution and Vortex Field
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

# Plot 1: Final Spatial Lattice Configuration
final_densities = energy_density[:, -1]
final_phases = phases[:, -1]

scatter = ax1.scatter(coords[:, 0], coords[:, 1], c=final_phases, cmap='hsv',
                      s=final_densities * 1200 + 100, edgecolors='black', vmin=-np.pi, vmax=np.pi)
cb = plt.colorbar(scatter, ax=ax1, label="Vortex Phase Angle (rad)")

# Phase flow vectors
u_vec = np.cos(final_phases)
v_vec = np.sin(final_phases)
ax1.quiver(coords[:, 0], coords[:, 1], u_vec, v_vec, color='black', alpha=0.6, pivot='middle')

ax1.set_title(fr"Localized Energy Shell ($C_6$ Plaquette, $m={CONFIG['vortex_charge_m']}$)", fontweight='bold')
ax1.set_aspect('equal')
ax1.axis('off')

# Plot 2: Shell Energy Level Evolution
ax2.plot(sol.t, energy_density[0, :], label="Center Node (Core)", linewidth=2.5, color='crimson')
ax2.plot(sol.t, np.mean(energy_density[1:, :], axis=0), label="Outer Ring (Hex Shell)",
         linewidth=2.5, linestyle='--', color='darkorange')

ax2.set_xlabel("Time $t$", fontsize=11)
ax2.set_ylabel(r"Localized Density $|\psi_j|^2$", fontsize=11)
ax2.set_title("Energy Level Settlement Across Tiers", fontweight='bold')
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend()

plt.tight_layout()
plt.show()