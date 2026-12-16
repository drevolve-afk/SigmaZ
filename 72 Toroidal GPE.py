import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.ndimage import laplace

# ==========================================================
# 1. Grid and Numerical Parameters
# ==========================================================
N = 64  # Spatial grid resolution per dimension
L = 10.0  # Box half-width [-L, L]
x = np.linspace(-L, L, N)
y = np.linspace(-L, L, N)
z = np.linspace(-L, L, N)
dx = x[1] - x[0]
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

# Simulation Constants
gamma = 0.5  # Nonlinear interaction strength
E_th = -1500.0  # Theoretical ground-state target energy
dt = 0.005  # Relaxation pseudo-time step
max_steps = 400  # Total relaxation steps per run


# ==========================================================
# 2. Physics / Field Initialization Functions
# ==========================================================
def compute_toroidal_ansatz(R_major, r_minor):
    """
    Generates a toroidal field configuration given major radius (R)
    and minor radius (r).
    """
    # Cylindrical radius in x-y plane
    R_cyl = np.sqrt(X ** 2 + Y ** 2)
    # Distance from center of torus core ring
    d_torus = np.sqrt((R_cyl - R_major) ** 2 + Z ** 2)

    # Gaussian-like localized toroidal core ansatz
    psi = np.exp(-(d_torus / max(r_minor, 1e-3)) ** 2)

    # Superimpose phase winding / topological structure (winding number w=1)
    phi = np.arctan2(Y, X)
    psi_complex = psi * np.exp(1j * phi)

    # Normalize field
    norm = np.sqrt(np.sum(np.abs(psi_complex) ** 2) * dx ** 3)
    if norm > 0:
        psi_complex /= norm
    return psi_complex


def compute_energy(psi):
    """
    Computes total energy E_tot = Kinetic + Potential/Nonlinear
    E = integral [ 1/2 |grad psi|^2 - (gamma/2) |psi|^4 ] d^3r
    """
    # Kinetic term via 3D Laplacian
    lap_psi = laplace(psi.real) + 1j * laplace(psi.imag)
    lap_psi /= (dx ** 2)

    E_kin = -0.5 * np.sum(np.conj(psi) * lap_psi).real * (dx ** 3)
    E_pot = -0.5 * gamma * np.sum(np.abs(psi) ** 4) * (dx ** 3)
    return E_kin + E_pot


def step_relaxation(psi):
    """
    Gradient descent / imaginary-time relaxation step:
    d_psi/dt = 0.5 * laplace(psi) + gamma * |psi|^2 * psi
    """
    lap_psi = laplace(psi.real) + 1j * laplace(psi.imag)
    lap_psi /= (dx ** 2)

    # Non-linear term
    dpsi = 0.5 * lap_psi + gamma * (np.abs(psi) ** 2) * psi
    psi_next = psi + dt * dpsi

    # Re-normalize to prevent unconstrained collapse/decay
    norm = np.sqrt(np.sum(np.abs(psi_next) ** 2) * dx ** 3)
    if norm > 0:
        psi_next /= norm
    return psi_next


# ==========================================================
# 3. Interactive Plot Setup
# ==========================================================
fig = plt.figure(figsize=(14, 6))
fig.canvas.manager.set_window_title('Toroidal Field Relaxation & Energy Residual Analyzer')

ax_field = fig.add_subplot(121)
ax_energy = fig.add_subplot(122)

plt.subplots_adjust(left=0.08, bottom=0.25, right=0.95, top=0.90, wspace=0.25)

# Initial Parameters
init_R = 4.0
init_r = 1.2


# Run initial simulation sequence
def run_simulation(R_maj, r_min):
    psi = compute_toroidal_ansatz(R_maj, r_min)
    history_E = []
    history_residual = []

    for step in range(max_steps):
        E_current = compute_energy(psi)
        residual = np.abs(E_current - E_th)
        history_E.append(E_current)
        history_residual.append(residual)

        psi = step_relaxation(psi)

    return psi, history_E, history_residual


psi_final, E_hist, residual_hist = run_simulation(init_R, init_r)

# Display Slice of |psi|^2 at Z = 0 (Midplane cross-section)
mid_idx = N // 2
density_slice = np.abs(psi_final[:, :, mid_idx]) ** 2
im = ax_field.imshow(
    density_slice.T,
    origin='lower',
    extent=[-L, L, -L, L],
    cmap='inferno'
)
ax_field.set_title(r"Toroidal Midplane Field Intensity $|\psi(x, y, z=0)|^2$")
ax_field.set_xlabel("x")
ax_field.set_ylabel("y")
cbar = fig.colorbar(im, ax=ax_field, shrink=0.75)
cbar.set_label("Field Density")

# Display Energy Residual Trajectory
steps_array = np.arange(max_steps)
line_res, = ax_energy.semilogy(steps_array, residual_hist, 'r-', lw=2, label=r'$|E_{\mathrm{tot}} - E_{\mathrm{th}}|$')
ax_energy.set_title("Energy Residual Convergence Trajectory")
ax_energy.set_xlabel("Relaxation Steps")
ax_energy.set_ylabel("Energy Difference (Log Scale)")
ax_energy.grid(True, which="both", ls="--", alpha=0.5)
ax_energy.legend(loc='upper right')

# Text readout for final step metrics
text_status = ax_energy.text(
    0.05, 0.10,
    f"Final E_tot: {E_hist[-1]:.4f}\nFinal Residual: {residual_hist[-1]:.4e}",
    transform=ax_energy.transAxes,
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

# ==========================================================
# 4. Interactive GUI Controls
# ==========================================================
ax_R = fig.add_axes([0.15, 0.12, 0.65, 0.03])
ax_r = fig.add_axes([0.15, 0.06, 0.65, 0.03])

slider_R = Slider(ax_R, 'Major Radius (R)', 1.0, 7.0, valinit=init_R, valstep=0.1)
slider_r = Slider(ax_r, 'Minor Radius (r)', 0.3, 3.0, valinit=init_r, valstep=0.05)


def update(val):
    R_val = slider_R.val
    r_val = slider_r.val

    # Re-run relaxation with updated ansatz radii
    psi_new, E_h, res_h = run_simulation(R_val, r_val)

    # Update field visualization
    dens_new = np.abs(psi_new[:, :, mid_idx]) ** 2
    im.set_data(dens_new.T)
    im.set_clim(vmin=dens_new.min(), vmax=dens_new.max())

    # Update residual plot
    line_res.set_ydata(res_h)
    ax_energy.relim()
    ax_energy.autoscale_view()

    # Update metrics readout text
    text_status.set_text(f"Final E_tot: {E_h[-1]:.4f}\nFinal Residual: {res_h[-1]:.4e}")

    fig.canvas.draw_idle()


slider_R.on_changed(update)
slider_r.on_changed(update)

plt.show()