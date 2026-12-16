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
max_steps = 400  # Total relaxation steps per run


# ==========================================================
# 2. Physics / Field Initialization
# ==========================================================
def compute_toroidal_ansatz(R_major, r_minor):
    """Generates a toroidal field configuration given major/minor radii."""
    R_cyl = np.sqrt(X ** 2 + Y ** 2)
    d_torus = np.sqrt((R_cyl - R_major) ** 2 + Z ** 2)

    psi = np.exp(-(d_torus / max(r_minor, 1e-3)) ** 2)
    phi = np.arctan2(Y, X)
    psi_complex = psi * np.exp(1j * phi)

    norm = np.sqrt(np.sum(np.abs(psi_complex) ** 2) * dx ** 3)
    if norm > 0:
        psi_complex /= norm
    return psi_complex


def compute_energy(psi):
    """Computes total energy E_tot = Kinetic + Potential/Nonlinear."""
    lap_psi = laplace(psi.real) + 1j * laplace(psi.imag)
    lap_psi /= (dx ** 2)

    E_kin = -0.5 * np.sum(np.conj(psi) * lap_psi).real * (dx ** 3)
    E_pot = -0.5 * gamma * np.sum(np.abs(psi) ** 4) * (dx ** 3)
    return E_kin + E_pot


def compute_gradient(psi):
    """Computes the energy functional gradient: dE/d(psi*)."""
    lap_psi = laplace(psi.real) + 1j * laplace(psi.imag)
    lap_psi /= (dx ** 2)
    return -0.5 * lap_psi - gamma * (np.abs(psi) ** 2) * psi


# ==========================================================
# 3. Heavy-Ball Momentum Relaxation Engine
# ==========================================================
def run_heavy_ball_simulation(R_maj, r_min, eta, beta):
    """
    Simulates field relaxation using Heavy-Ball momentum:
    v_{k+1} = beta * v_k - eta * grad(E)
    psi_{k+1} = psi_k + v_{k+1}
    """
    psi = compute_toroidal_ansatz(R_maj, r_min)
    v = np.zeros_like(psi)  # Velocity / momentum memory vector

    history_E = []
    history_residual = []

    for step in range(max_steps):
        E_current = compute_energy(psi)
        residual = np.abs(E_current - E_th)
        history_E.append(E_current)
        history_residual.append(residual)

        # Calculate functional gradient
        grad = compute_gradient(psi)

        # Heavy-Ball update equation
        v = beta * v - eta * grad
        psi_next = psi + v

        # Normalize to maintain norm constraint
        norm = np.sqrt(np.sum(np.abs(psi_next) ** 2) * dx ** 3)
        if norm > 0:
            psi_next /= norm

        psi = psi_next

    return psi, history_E, history_residual


# ==========================================================
# 4. Interactive GUI Setup
# ==========================================================
fig = plt.figure(figsize=(15, 7))
fig.canvas.manager.set_window_title('Heavy-Ball Momentum Toroidal Solver')

ax_field = fig.add_subplot(121)
ax_energy = fig.add_subplot(122)

plt.subplots_adjust(left=0.08, bottom=0.32, right=0.95, top=0.90, wspace=0.25)

# Default Control Values
init_R = 4.0
init_r = 1.2
init_eta = 0.005  # Learning rate / step size
init_beta = 0.85  # Momentum parameter (0 = standard descent, >0 = Heavy-Ball)

psi_final, E_hist, residual_hist = run_heavy_ball_simulation(init_R, init_r, init_eta, init_beta)

# Spatial Density Map (Z = 0 Cut)
mid_idx = N // 2
density_slice = np.abs(psi_final[:, :, mid_idx]) ** 2
im = ax_field.imshow(
    density_slice.T,
    origin='lower',
    extent=[-L, L, -L, L],
    cmap='inferno'
)
ax_field.set_title(r"Toroidal Field Intensity $|\psi(x, y, z=0)|^2$")
ax_field.set_xlabel("x")
ax_field.set_ylabel("y")
cbar = fig.colorbar(im, ax=ax_field, shrink=0.75)
cbar.set_label("Field Density")

# Residual Trajectory
steps_array = np.arange(max_steps)
line_res, = ax_energy.semilogy(steps_array, residual_hist, 'r-', lw=2, label=r'$|E_{\mathrm{tot}} - E_{\mathrm{th}}|$')
ax_energy.set_title("Energy Residual Trajectory (Heavy-Ball Acceleration)")
ax_energy.set_xlabel("Steps")
ax_energy.set_ylabel("Residual (Log Scale)")
ax_energy.grid(True, which="both", ls="--", alpha=0.5)
ax_energy.legend(loc='upper right')

# Readout text
text_status = ax_energy.text(
    0.05, 0.10,
    f"Final E_tot: {E_hist[-1]:.4f}\nFinal Residual: {residual_hist[-1]:.4e}",
    transform=ax_energy.transAxes,
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

# Slider Widgets
ax_R = fig.add_axes([0.12, 0.20, 0.75, 0.025])
ax_r = fig.add_axes([0.12, 0.15, 0.75, 0.025])
ax_eta = fig.add_axes([0.12, 0.10, 0.75, 0.025])
ax_beta = fig.add_axes([0.12, 0.05, 0.75, 0.025])

slider_R = Slider(ax_R, 'Major Radius (R)', 1.0, 7.0, valinit=init_R, valstep=0.1)
slider_r = Slider(ax_r, 'Minor Radius (r)', 0.3, 3.0, valinit=init_r, valstep=0.05)
slider_eta = Slider(ax_eta, 'Step Size (η)', 0.001, 0.02, valinit=init_eta, valstep=0.001)
slider_beta = Slider(ax_beta, 'Momentum (β)', 0.0, 0.98, valinit=init_beta, valstep=0.02)


def update(val):
    R_val = slider_R.val
    r_val = slider_r.val
    eta_val = slider_eta.val
    beta_val = slider_beta.val

    psi_new, E_h, res_h = run_heavy_ball_simulation(R_val, r_val, eta_val, beta_val)

    # Update field image
    dens_new = np.abs(psi_new[:, :, mid_idx]) ** 2
    im.set_data(dens_new.T)
    im.set_clim(vmin=dens_new.min(), vmax=dens_new.max())

    # Update convergence plot
    line_res.set_ydata(res_h)
    ax_energy.relim()
    ax_energy.autoscale_view()

    # Update readout
    text_status.set_text(f"Final E_tot: {E_h[-1]:.4f}\nFinal Residual: {res_h[-1]:.4e}")

    fig.canvas.draw_idle()


slider_R.on_changed(update)
slider_r.on_changed(update)
slider_eta.on_changed(update)
slider_beta.on_changed(update)

plt.show()