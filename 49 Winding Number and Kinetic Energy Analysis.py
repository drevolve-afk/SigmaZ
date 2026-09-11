import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# -----------------------------------------------------------------------------
# 1. Grid & Physical Setup ($\Sigma$Z Framework Parameters)
# -----------------------------------------------------------------------------
N = 256  # Spatial resolution
L = 24.0  # Grid size [-L/2, L/2]
dx = L / N
x = np.linspace(-L / 2, L / 2, N, endpoint=False)
y = np.linspace(-L / 2, L / 2, N, endpoint=False)
X, Y = np.meshgrid(x, y)

# Fourier momentum grid for spectral operators
kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi
ky = np.fft.fftfreq(N, d=dx) * 2 * np.pi
KX, KY = np.meshgrid(kx, ky)
K2 = KX ** 2 + KY ** 2

hbar = 1.0
m = 1.0
g = 1.0
n0 = 1.0

# Calibrated core healing length ratio: xi ~ r_core ≈ 0.4641 * a0
a0 = 2.4
core_ratio = 0.4641
xi = core_ratio * a0

dtau = 0.005  # Imaginary time step
steps_per_frame = 10
total_frames = 100

# Total norm targeted during relaxation
target_norm = np.sqrt(np.sum(np.ones((N, N)) * n0) * dx ** 2)

# -----------------------------------------------------------------------------
# 2. Non-local PSF Convolution Kernel Setup
# -----------------------------------------------------------------------------
R_sq = X ** 2 + Y ** 2
psf_real = np.exp(-R_sq / (2.0 * xi ** 2))
psf_real /= np.sum(psf_real)  # Normalize kernel
psf_kernel_k = np.fft.fft2(psf_real)


def apply_psf_filter(field):
    """Applies the non-local Point Spread Function (PSF) filter in Fourier space."""
    return np.real(np.fft.ifft2(np.fft.fft2(field) * psf_kernel_k))


# -----------------------------------------------------------------------------
# 3. 1-6-6-12 Initial Geometry & Pinning Potential
# -----------------------------------------------------------------------------
vortex_coords = [(0.0, 0.0)]
vortex_charges = [+1]

# Ring 1: 6 vortices
for i in range(6):
    ang = i * (2 * np.pi / 6)
    vortex_coords.append((a0 * np.cos(ang), a0 * np.sin(ang)))
    vortex_charges.append(-1)

# Ring 2: 6 vortices
for i in range(6):
    ang = i * (2 * np.pi / 6) + np.pi / 6
    vortex_coords.append((a0 * np.sqrt(3) * np.cos(ang), a0 * np.sqrt(3) * np.sin(ang)))
    vortex_charges.append(+1)

# Ring 3: 12 vortices
for i in range(12):
    ang = i * (2 * np.pi / 12)
    vortex_coords.append((2 * a0 * np.cos(ang), 2 * a0 * np.sin(ang)))
    vortex_charges.append(-1 if i % 2 == 0 else +1)

vortex_coords = np.array(vortex_coords)
vortex_charges = np.array(vortex_charges)

# Initialize seed wavefunction with phase winding and PSF core smoothing
psi = np.ones((N, N), dtype=complex) * np.sqrt(n0)
for (vx, vy), charge in zip(vortex_coords, vortex_charges):
    r = np.hypot(X - vx, Y - vy)
    theta = np.arctan2(Y - vy, X - vx)
    profile = r / np.sqrt(r ** 2 + 2 * xi ** 2)
    psi *= profile * np.exp(1j * charge * theta)

# Hexagonal optical pinning potential + harmonic boundary trap
k_mag = 2 * np.pi / a0
k1 = np.array([k_mag, 0.0])
k2 = np.array([-k_mag / 2, k_mag * np.sqrt(3) / 2])
k3 = np.array([-k_mag / 2, -k_mag * np.sqrt(3) / 2])

V_0 = 1.5
V_pin = -V_0 * (
        np.cos(k1[0] * X + k1[1] * Y) +
        np.cos(k2[0] * X + k2[1] * Y) +
        np.cos(k3[0] * X + k3[1] * Y)
)
V_trap = 0.5 * 0.015 ** 2 * (X ** 2 + Y ** 2) ** 2
V_total = V_pin + V_trap

# Imaginary time kinetic operator: exp(-hbar * K^2 * dtau / (2*m))
exp_K_iT = np.exp(-(hbar * K2 / (2 * m)) * (dtau / 2.0))


def step_gpe_imaginary(psi_in):
    """Advances state by dtau in imaginary time with PSF non-local regulation."""
    # Half step kinetic diffusion
    psi_k = np.fft.fft2(psi_in) * exp_K_iT
    psi_tmp = np.fft.ifft2(psi_k)

    # Full step potential with PSF-convolved density interaction (Non-local back-reaction)
    density = np.abs(psi_tmp) ** 2
    regulated_density = apply_psf_filter(density)

    V_eff = V_total + g * regulated_density
    psi_tmp *= np.exp(-V_eff * dtau / hbar)

    # Half step kinetic diffusion
    psi_k = np.fft.fft2(psi_tmp) * exp_K_iT
    psi_out = np.fft.ifft2(psi_k)

    # Renormalization to fix total particle number N
    current_norm = np.sqrt(np.sum(np.abs(psi_out) ** 2) * dx ** 2)
    psi_out *= (target_norm / current_norm)
    return psi_out


# -----------------------------------------------------------------------------
# 4. Relaxation Pre-computation
# -----------------------------------------------------------------------------
print(f"Running PSF-Regulated Imaginary Time Propagation ({total_frames} iterations)...")
history_dens = []
history_phase = []

for frame in range(total_frames):
    for _ in range(steps_per_frame):
        psi = step_gpe_imaginary(psi)

    history_dens.append(np.abs(psi) ** 2)
    history_phase.append(np.angle(psi))

print("Relaxation complete. Displaying regularized equilibrium state.")


# -----------------------------------------------------------------------------
# 5. Topological Winding & Kinetic Energy Analysis Function
# -----------------------------------------------------------------------------
def analyze_relaxed_state(psi_final, grid_dx, grid_L):
    """
    Calculates the topological winding number around the core
    and maps the local kinetic energy distribution of the relaxed state.
    """
    res = psi_final.shape[0]

    # Spatial Gradients
    dpsi_dy, dpsi_dx = np.gradient(psi_final, grid_dx, axis=(0, 1))
    kin_energy_density = 0.5 * (np.abs(dpsi_dx) ** 2 + np.abs(dpsi_dy) ** 2)

    # Topological Winding Number (Q) via loop contour integration
    center_idx = res // 2
    radius_pixels = int(3.0 / grid_dx)

    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    loop_x = center_idx + radius_pixels * np.cos(angles)
    loop_y = center_idx + radius_pixels * np.sin(angles)

    xi_idx = np.clip(np.round(loop_x).astype(int), 0, res - 1)
    yi_idx = np.clip(np.round(loop_y).astype(int), 0, res - 1)

    loop_psi = psi_final[yi_idx, xi_idx]
    loop_phase = np.angle(loop_psi)

    phase_diff = np.diff(np.unwrap(loop_phase))
    winding_number = np.sum(phase_diff) / (2 * np.pi)

    print(f"\n--- Topological & Energetic Diagnostics ---")
    print(f"Calculated Winding Number (Q): {round(float(winding_number))}")
    print(f"Maximum Kinetic Energy Density: {np.max(kin_energy_density):.4f}")

    # Diagnostics Visualization Figure
    fig_diag, axes_diag = plt.subplots(1, 2, figsize=(11, 5), dpi=300)

    im0 = axes_diag[0].imshow(kin_energy_density, extent=[-grid_L / 2, grid_L / 2, -grid_L / 2, grid_L / 2],
                              origin='lower', cmap='inferno')
    axes_diag[0].set_title(r'Local Kinetic Energy Density $E_{\text{kin}}(x, y)$', fontsize=11)
    axes_diag[0].set_xlabel("$x$")
    axes_diag[0].set_ylabel("$y$")
    fig_diag.colorbar(im0, ax=axes_diag[0], label=r'$E_{\text{kin}}$')

    phase_map = np.angle(psi_final)
    im1 = axes_diag[1].imshow(phase_map, extent=[-grid_L / 2, grid_L / 2, -grid_L / 2, grid_L / 2], origin='lower',
                              cmap='twilight', vmin=-np.pi, vmax=np.pi)
    axes_diag[1].plot((loop_x - res / 2) * (grid_L / res), (loop_y - res / 2) * (grid_L / res), 'w--', lw=1.5,
                      label='Winding Integration Path')
    axes_diag[1].set_title(rf'Winding Path Integration ($Q \approx {round(float(winding_number))}$)', fontsize=11)
    axes_diag[1].set_xlabel("$x$")
    axes_diag[1].legend(loc='upper right', fontsize=8)
    fig_diag.colorbar(im1, ax=axes_diag[1], label=r'$\arg(\psi)$')

    plt.tight_layout()
    plt.show()


# Run the diagnostic analysis on the final relaxed wavefunction
analyze_relaxed_state(psi, dx, L)

# -----------------------------------------------------------------------------
# 6. Interactive Visualization (Time Slider UI)
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))
plt.subplots_adjust(bottom=0.2)

im_dens = ax1.imshow(history_dens[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='viridis', vmin=0,
                     vmax=1.5)
ax1.set_title(r'PSF-Regulated Density $|\psi|^2$ ($\xi \approx 0.4641 a_0$)')
ax1.set_xlabel("x")
ax1.set_ylabel("y")
fig.colorbar(im_dens, ax=ax1, fraction=0.046, pad=0.04)

im_phase = ax2.imshow(history_phase[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='twilight',
                      vmin=-np.pi, vmax=np.pi)
ax2.set_title("Ground State Phase Map $\\arg(\\psi)$")
ax2.set_xlabel("x")
fig.colorbar(im_phase, ax=ax2, fraction=0.046, pad=0.04)

ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
time_slider = Slider(
    ax=ax_slider,
    label='Relax Step',
    valmin=0,
    valmax=total_frames - 1,
    valinit=0,
    valfmt='%0.0f'
)


def update(val):
    frame = int(time_slider.val)
    im_dens.set_data(history_dens[frame])
    im_phase.set_data(history_phase[frame])
    fig.canvas.draw_idle()


time_slider.on_changed(update)
plt.show()