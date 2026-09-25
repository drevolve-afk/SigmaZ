import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# -----------------------------------------------------------------------------
# 1. Grid & Physical Setup
# -----------------------------------------------------------------------------
N = 256  # Spatial resolution
L = 24.0  # Grid size [-L/2, L/2]
dx = L / N
x = np.linspace(-L / 2, L / 2, N, endpoint=False)
y = np.linspace(-L / 2, L / 2, N, endpoint=False)
X, Y = np.meshgrid(x, y)

# Fourier momentum grid
kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi
ky = np.fft.fftfreq(N, d=dx) * 2 * np.pi
KX, KY = np.meshgrid(kx, ky)
K2 = KX ** 2 + KY ** 2

hbar = 1.0
m = 1.0
g = 1.0
n0 = 1.0
xi = 1.0 / np.sqrt(2 * g * n0)

# Boundary sponge mask
R_grid = np.hypot(X, Y)
mask_boundary = np.exp(-((R_grid / (0.45 * L)) ** 12))

# Initial Geometry & Simulation Settings
r_hub_init = 4.0  # Off-center displacement r for four quadrupolar hubs
V0_init = 1.5  # Pinning potential depth
Omega_init = 0.15  # Rotation rate
total_frames = 100  # Updated to 100 recorded time steps
steps_per_frame = 2  # Solver steps per frame

target_norm = np.sqrt(np.sum(np.ones((N, N)) * n0) * dx ** 2)


# -----------------------------------------------------------------------------
# 2. Quadrupolar Shell Geometry & Physics Operators
# -----------------------------------------------------------------------------
def build_quadrupolar_pinning(r_hub, V0):
    """Constructs a 4-site Cartesian potential with wells centered at (+/- r_hub, +/- r_hub)."""
    k_x = np.pi / r_hub
    k_y = np.pi / r_hub

    V_pin = -V0 * (np.cos(k_x * X) ** 2 + np.cos(k_y * Y) ** 2)
    V_trap = 0.5 * 0.005 ** 2 * (X ** 4 + Y ** 4)  # Soft square bounding trap
    return V_pin + V_trap


def initialize_quadrupolar_plaquette(r_hub):
    """Initializes 4 vortex shells at Cartesian hubs: (+/- r_hub, +/- r_hub)."""
    hubs = [
        (r_hub, r_hub, +1),  # Top-Right
        (-r_hub, r_hub, -1),  # Top-Left
        (-r_hub, -r_hub, +1),  # Bottom-Left
        (r_hub, -r_hub, -1)  # Bottom-Right
    ]

    psi_init = np.ones((N, N), dtype=complex) * np.sqrt(n0)
    r_shell = 1.2

    for hx, hy, hub_charge in hubs:
        # Central hub vortex
        r_c = np.hypot(X - hx, Y - hy)
        theta_c = np.arctan2(Y - hy, X - hx)
        profile_c = r_c / np.sqrt(r_c ** 2 + 2 * xi ** 2)
        psi_init *= profile_c * np.exp(1j * hub_charge * theta_c)

        # 4 Satellite vortices surrounding each hub (Quadrupolar Shell)
        for i in range(4):
            ang = i * (np.pi / 2)
            vx = hx + r_shell * np.cos(ang)
            vy = hy + r_shell * np.sin(ang)

            r_s = np.hypot(X - vx, Y - vy)
            theta_s = np.arctan2(Y - vy, X - vx)
            profile_s = r_s / np.sqrt(r_s ** 2 + 2 * xi ** 2)

            sat_charge = -hub_charge
            psi_init *= profile_s * np.exp(1j * sat_charge * theta_s)

    return psi_init * mask_boundary


def compute_Lz(psi_in):
    """Numerically stable calculation of Lz = x*py - y*px."""
    psi_k = np.fft.fft2(psi_in)
    dpsi_dx = np.fft.ifft2(1j * KX * psi_k)
    dpsi_dy = np.fft.ifft2(1j * KY * psi_k)
    return -1j * hbar * (X * dpsi_dy - Y * dpsi_dx)


def step_hfb_rotating(psi_in, V_total, Omega, dtau=0.005):
    """Split-operator step under rotating frame."""
    exp_K = np.exp(-(hbar * K2 / (2 * m)) * (dtau / 2.0))

    # Kinetic half-step
    psi_k = np.fft.fft2(psi_in) * exp_K
    psi_tmp = np.fft.ifft2(psi_k)

    # Rotation term
    if Omega > 1e-12:
        Lz_psi = compute_Lz(psi_tmp)
        psi_tmp = psi_tmp - (dtau / hbar) * Omega * Lz_psi

    # Potential step
    V_eff = V_total + g * np.abs(psi_tmp) ** 2
    psi_tmp *= np.exp(-V_eff * dtau / hbar)

    # Kinetic half-step
    psi_k = np.fft.fft2(psi_tmp) * exp_K
    psi_out = np.fft.ifft2(psi_k) * mask_boundary

    # Normalization
    current_norm = np.sqrt(np.sum(np.abs(psi_out) ** 2) * dx ** 2)
    if current_norm > 1e-12:
        psi_out *= (target_norm / current_norm)
    return psi_out


def run_time_series(r_hub, V0, Omega):
    """Propagates state history across discrete time frames."""
    V_total = build_quadrupolar_pinning(r_hub, V0)
    psi = initialize_quadrupolar_plaquette(r_hub)

    box_size = r_hub * 2.5
    crop = (np.abs(x) <= box_size)

    dens_frames = []
    phase_frames = []
    plaq_frames = []

    for _ in range(total_frames):
        for _ in range(steps_per_frame):
            psi = step_hfb_rotating(psi, V_total, Omega)

        dens_frames.append(np.abs(psi) ** 2)
        phase_frames.append(np.angle(psi))
        plaq_frames.append(np.abs(psi[np.ix_(crop, crop)]) ** 2)

    return dens_frames, phase_frames, plaq_frames


# Initial Run
history_dens, history_phase, history_plaq = run_time_series(r_hub_init, V0_init, Omega_init)

# -----------------------------------------------------------------------------
# 3. Visualization Interface
# -----------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 6))
plt.subplots_adjust(bottom=0.35, wspace=0.3)

ax1 = fig.add_subplot(131)
ax2 = fig.add_subplot(132)
ax3 = fig.add_subplot(133)

box_init = r_hub_init * 2.5

# Panel 1: Full System Density
im_dens = ax1.imshow(history_dens[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='viridis', vmin=0,
                     vmax=1.5)
ax1.set_title(r"Full Density $|\psi|^2$")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
fig.colorbar(im_dens, ax=ax1, fraction=0.046, pad=0.04)

# Panel 2: Phase Field showing 4-Hub Winding
im_phase = ax2.imshow(history_phase[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='twilight',
                      vmin=-np.pi, vmax=np.pi)
ax2.set_title(r"Phase Winding $\arg(\psi)$")
ax2.set_xlabel("x")
fig.colorbar(im_phase, ax=ax2, fraction=0.046, pad=0.04)

# Panel 3: Zoomed Cartesian Plaquette Box
im_plaq = ax3.imshow(history_plaq[0], extent=[-box_init, box_init, -box_init, box_init], origin='lower', cmap='magma')
ax3.set_title("Cartesian Plaquette Frame")
ax3.set_xlabel("x")
ax3.set_ylabel("y")
fig.colorbar(im_plaq, ax=ax3, fraction=0.046, pad=0.04)

# -----------------------------------------------------------------------------
# 4. Interactive Sliders
# -----------------------------------------------------------------------------
ax_time = plt.axes([0.15, 0.22, 0.65, 0.03])
ax_rot = plt.axes([0.15, 0.16, 0.65, 0.03])
ax_v0 = plt.axes([0.15, 0.11, 0.65, 0.03])
ax_rhub = plt.axes([0.15, 0.06, 0.65, 0.03])

# Slider range automatically matches 0 to 99 for 100 frames
s_time = Slider(ax_time, 'Time Step (Frame)', 0, total_frames - 1, valinit=0, valfmt='%d')
s_rot = Slider(ax_rot, r'Rotation Rate ($\Omega$)', 0.0, 0.5, valinit=Omega_init, valfmt='%0.2f')
s_v0 = Slider(ax_v0, r'Pinning Strength ($V_0$)', 0.0, 4.0, valinit=V0_init, valfmt='%0.2f')
s_rhub = Slider(ax_rhub, r'Hub Offset ($r$)', 2.0, 7.0, valinit=r_hub_init, valfmt='%0.2f')

ax_button = plt.axes([0.83, 0.11, 0.11, 0.08])
btn_recalc = Button(ax_button, 'Re-run\nSimulation', hovercolor='0.97')


def update_frame(val):
    frame = int(s_time.val)
    im_dens.set_data(history_dens[frame])
    im_phase.set_data(history_phase[frame])
    im_plaq.set_data(history_plaq[frame])
    fig.canvas.draw_idle()


def recompute_and_update(event):
    global history_dens, history_phase, history_plaq

    Omega = s_rot.val
    V0 = s_v0.val
    r_hub = s_rhub.val

    history_dens, history_phase, history_plaq = run_time_series(r_hub, V0, Omega)

    box_size = r_hub * 2.5
    im_plaq.set_extent([-box_size, box_size, -box_size, box_size])
    ax3.set_xlim(-box_size, box_size)
    ax3.set_ylim(-box_size, box_size)

    s_time.set_val(0)
    update_frame(0)


s_time.on_changed(update_frame)
btn_recalc.on_clicked(recompute_and_update)

plt.show()