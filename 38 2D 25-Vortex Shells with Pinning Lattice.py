import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# -----------------------------------------------------------------------------
# 1. Grid & Physical Constants
# -----------------------------------------------------------------------------
N = 256  # Higher resolution for multi-vortex lattice
L = 24.0  # Grid extent [-L/2, L/2]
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
xi = 1.0 / np.sqrt(2 * g * n0)  # Healing length (~0.707)

dt = 0.015
steps_per_frame = 6
total_frames = 120

# -----------------------------------------------------------------------------
# 2. Geometry Setup: 1-6-6-12 Shell Coordinates & Charges
# -----------------------------------------------------------------------------
a0 = 2.4  # Base lattice spacing (~3.4 * healing length)

vortex_coords = []
vortex_charges = []

# Center (Shell 0): 1 Vortex
vortex_coords.append((0.0, 0.0))
vortex_charges.append(+1)

# Ring 1 (Shell 1): 6 Vortices at r = a0
for i in range(6):
    angle = i * (2 * np.pi / 6)
    vortex_coords.append((a0 * np.cos(angle), a0 * np.sin(angle)))
    vortex_charges.append(-1)  # Alternating sign relative to center

# Ring 2 (Shell 2): 6 Vortices at r = a0 * sqrt(3) (Interleaved)
for i in range(6):
    angle = i * (2 * np.pi / 6) + np.pi / 6
    vortex_coords.append((a0 * np.sqrt(3) * np.cos(angle), a0 * np.sqrt(3) * np.sin(angle)))
    vortex_charges.append(+1)

# Ring 3 (Shell 3): 12 Vortices at r = 2 * a0
for i in range(12):
    angle = i * (2 * np.pi / 12)
    vortex_coords.append((2 * a0 * np.cos(angle), 2 * a0 * np.sin(angle)))
    vortex_charges.append(-1 if i % 2 == 0 else +1)

vortex_coords = np.array(vortex_coords)
vortex_charges = np.array(vortex_charges)

# -----------------------------------------------------------------------------
# 3. Wavefunction Initialization & Hexagonal Pinning Potential
# -----------------------------------------------------------------------------
psi = np.ones((N, N), dtype=complex) * np.sqrt(n0)

# Multiply phase wind and density cores for all 25 vortices
for (vx, vy), charge in zip(vortex_coords, vortex_charges):
    r = np.hypot(X - vx, Y - vy)
    theta = np.arctan2(Y - vy, X - vx)
    profile = r / np.sqrt(r ** 2 + 2 * xi ** 2)
    psi *= profile * np.exp(1j * charge * theta)

# Construction of Hexagonal Optical Lattice Potential V_pin(r)
# Formed by 3 wavevectors offset by 120 degrees
k_mag = 2 * np.pi / a0
k1 = np.array([k_mag, 0.0])
k2 = np.array([-k_mag / 2, k_mag * np.sqrt(3) / 2])
k3 = np.array([-k_mag / 2, -k_mag * np.sqrt(3) / 2])

V_0 = 1.2  # Pinning well depth
V_pin = -V_0 * (
        np.cos(k1[0] * X + k1[1] * Y) +
        np.cos(k2[0] * X + k2[1] * Y) +
        np.cos(k3[0] * X + k3[1] * Y)
)

# Harmonic boundary trap to contain background condensate
V_trap = 0.5 * 0.015 ** 2 * (X ** 2 + Y ** 2) ** 2
V_total = V_pin + V_trap

# Kinetic Split-step Operator
exp_K = np.exp(-1j * (hbar * K2 / (2 * m)) * (dt / 2))


def step_gpe(psi_in):
    """Executes single time-advance step via Split-Step Fourier Method."""
    psi_k = np.fft.fft2(psi_in) * exp_K
    psi_tmp = np.fft.ifft2(psi_k)

    V_eff = V_total + g * np.abs(psi_tmp) ** 2
    psi_tmp *= np.exp(-1j * V_eff * dt / hbar)

    psi_k = np.fft.fft2(psi_tmp) * exp_K
    return np.fft.ifft2(psi_k)


# -----------------------------------------------------------------------------
# 4. Pre-computation Execution
# -----------------------------------------------------------------------------
print(f"Pre-computing {total_frames} frames for 25-vortex 1-6-6-12 system...")
history_dens = []
history_phase = []

for frame in range(total_frames):
    for _ in range(steps_per_frame):
        psi = step_gpe(psi)

    history_dens.append(np.abs(psi) ** 2)
    history_phase.append(np.angle(psi))

print("Calculation finished. Launching GUI.")

# -----------------------------------------------------------------------------
# 5. Interactive GUI Viewer
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))
plt.subplots_adjust(bottom=0.2)

im_dens = ax1.imshow(history_dens[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='viridis', vmin=0,
                     vmax=1.5)
ax1.set_title("Condensate Density $|\\psi|^2$ & Pinning Wells")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
fig.colorbar(im_dens, ax=ax1, fraction=0.046, pad=0.04)

# Overlay initial lattice sites
ax1.plot(vortex_coords[vortex_charges == 1, 0], vortex_coords[vortex_charges == 1, 1], 'r+', markersize=7,
         label='+1 Cores')
ax1.plot(vortex_coords[vortex_charges == -1, 0], vortex_coords[vortex_charges == -1, 1], 'b_', markersize=7,
         label='-1 Cores')
ax1.legend(loc='upper right', fontsize=8)

im_phase = ax2.imshow(history_phase[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='twilight',
                      vmin=-np.pi, vmax=np.pi)
ax2.set_title("Lattice Phase Map $\\arg(\\psi)$")
ax2.set_xlabel("x")
fig.colorbar(im_phase, ax=ax2, fraction=0.046, pad=0.04)

# Time Scrubbing Slider
ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
time_slider = Slider(
    ax=ax_slider,
    label='Frame',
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