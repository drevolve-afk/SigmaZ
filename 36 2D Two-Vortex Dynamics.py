import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------------------------------------------------------
# 1. Simulation Setup & Grid Parameters
# -----------------------------------------------------------------------------
N = 128  # Grid resolution (NxN)
L = 20.0  # Domain size [-L/2, L/2]
dx = L / N
x = np.linspace(-L / 2, L / 2, N, endpoint=False)
y = np.linspace(-L / 2, L / 2, N, endpoint=False)
X, Y = np.meshgrid(x, y)

# Fourier space setup
dk = 2 * np.pi / L
kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi
ky = np.fft.fftfreq(N, d=dx) * 2 * np.pi
KX, KY = np.meshgrid(kx, ky)
K2 = KX ** 2 + KY ** 2

# Physics parameters (dimensionless GPE: i dψ/dt = [-1/2 ∇² + V + g|ψ|²] ψ)
hbar = 1.0
m = 1.0
g = 1.0  # Non-linear coupling strength
n0 = 1.0  # Background density
xi = 1.0 / np.sqrt(2 * g * n0)  # Healing length ~ 0.707

dt = 0.02  # Time step
steps_per_frame = 5

# -----------------------------------------------------------------------------
# 2. Initial Condition: Two Vortices
# -----------------------------------------------------------------------------
# Vortex configuration:
# Charge signs: (+1, +1) for co-rotating pair, (+1, -1) for counter-rotating dipole
charge1, charge2 = +1, +1
pos1 = np.array([-2.5, 0.0])  # Initial position vortex 1
pos2 = np.array([2.5, 0.0])  # Initial position vortex 2


def vortex_ansatz(X, Y, pos, charge):
    r = np.hypot(X - pos[0], Y - pos[1])
    theta = np.arctan2(Y - pos[1], X - pos[0])
    # Core density profile approximation: f(r) ~ r / sqrt(r^2 + 2*xi^2)
    profile = r / np.sqrt(r ** 2 + 2 * xi ** 2)
    return profile * np.exp(1j * charge * theta)


# Initialize wavefunction as product of two vortex profiles
psi = np.sqrt(n0) * vortex_ansatz(X, Y, pos1, charge1) * vortex_ansatz(X, Y, pos2, charge2)

# Harmonic trapping potential to constrain condensate edges
V_ext = 0.5 * 0.02 ** 2 * (X ** 2 + Y ** 2)

# Split-step kinetic and potential operators
exp_K = np.exp(-1j * (hbar * K2 / (2 * m)) * (dt / 2))


def step_gpe(psi):
    """Advances wavefunction by time step dt using Split-Step Fourier Method."""
    # Half step in kinetic space
    psi_k = np.fft.fft2(psi) * exp_K
    psi = np.fft.ifft2(psi_k)

    # Full step in position space (Potential + Non-linear interaction)
    V_eff = V_ext + g * np.abs(psi) ** 2
    psi *= np.exp(-1j * V_eff * dt / hbar)

    # Half step in kinetic space
    psi_k = np.fft.fft2(psi) * exp_K
    psi = np.fft.ifft2(psi_k)
    return psi


# -----------------------------------------------------------------------------
# 3. Core Tracking Helper
# -----------------------------------------------------------------------------
def find_vortex_cores(psi, num_cores=2):
    """Locates vortex cores by identifying local minima in density near phase singularities."""
    density = np.abs(psi) ** 2
    # Find global lowest density points away from outer boundaries
    mask = (np.abs(X) < L / 2 - 2) & (np.abs(Y) < L / 2 - 2)
    valid_density = np.where(mask, density, np.inf)

    flat_indices = np.argsort(valid_density.ravel())[:num_cores * 10]
    coords = []
    for idx in flat_indices:
        iy, ix = np.unravel_index(idx, (N, N))
        pt = np.array([x[ix], y[iy]])
        if all(np.linalg.norm(pt - c) > 1.5 * dx for c in coords):
            coords.append(pt)
            if len(coords) == num_cores:
                break
    return coords


# -----------------------------------------------------------------------------
# 4. Visualization Setup
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

# Density Plot
im_dens = ax1.imshow(np.abs(psi) ** 2, extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='viridis', vmin=0,
                     vmax=1.2)
ax1.set_title("Condensate Density $|\\psi|^2$")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
fig.colorbar(im_dens, ax=ax1, fraction=0.046, pad=0.04)

# Phase Plot
im_phase = ax2.imshow(np.angle(psi), extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='twilight',
                      vmin=-np.pi, vmax=np.pi)
ax2.set_title("Phase Map $\\arg(\\psi)$")
ax2.set_xlabel("x")
fig.colorbar(im_phase, ax=ax2, fraction=0.046, pad=0.04)

# Vortex Position Markers
core_markers_1, = ax1.plot([], [], 'ro', markersize=6, label='Vortex Cores')
core_markers_2, = ax2.plot([], [], 'white', marker='o', linestyle='', markersize=6)
ax1.legend(loc='upper right')

traj1_x, traj1_y = [], []
traj2_x, traj2_y = [], []
line_traj1, = ax1.plot([], [], 'r--', alpha=0.6)
line_traj2, = ax1.plot([], [], 'r--', alpha=0.6)


# -----------------------------------------------------------------------------
# 5. Animation Update
# -----------------------------------------------------------------------------
def update(frame):
    global psi
    for _ in range(steps_per_frame):
        psi = step_gpe(psi)

    density = np.abs(psi) ** 2
    phase = np.angle(psi)

    im_dens.set_data(density)
    im_phase.set_data(phase)

    cores = find_vortex_cores(psi)
    if len(cores) >= 2:
        cx = [c[0] for c in cores]
        cy = [c[1] for c in cores]
        core_markers_1.set_data(cx, cy)
        core_markers_2.set_data(cx, cy)

        traj1_x.append(cx[0])
        traj1_y.append(cy[0])
        traj2_x.append(cx[1])
        traj2_y.append(cy[1])

        line_traj1.set_data(traj1_x, traj1_y)
        line_traj2.set_data(traj2_x, traj2_y)

    return im_dens, im_phase, core_markers_1, core_markers_2, line_traj1, line_traj2


anim = FuncAnimation(fig, update, frames=200, interval=30, blit=True)
plt.tight_layout()
plt.show()