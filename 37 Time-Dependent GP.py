import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# -----------------------------------------------------------------------------
# 1. Simulation Setup & Grid Parameters
# -----------------------------------------------------------------------------
N = 128
L = 20.0
dx = L / N
x = np.linspace(-L / 2, L / 2, N, endpoint=False)
y = np.linspace(-L / 2, L / 2, N, endpoint=False)
X, Y = np.meshgrid(x, y)

dk = 2 * np.pi / L
kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi
ky = np.fft.fftfreq(N, d=dx) * 2 * np.pi
KX, KY = np.meshgrid(kx, ky)
K2 = KX ** 2 + KY ** 2

hbar = 1.0
m = 1.0
g = 1.0
n0 = 1.0
xi = 1.0 / np.sqrt(2 * g * n0)

dt = 0.02
steps_per_frame = 5
total_frames = 150  # Number of frames to pre-compute

# -----------------------------------------------------------------------------
# 2. Initial Condition: Two Vortices
# -----------------------------------------------------------------------------
charge1, charge2 = +1, +1
pos1 = np.array([-2.5, 0.0])
pos2 = np.array([2.5, 0.0])


def vortex_ansatz(X, Y, pos, charge):
    r = np.hypot(X - pos[0], Y - pos[1])
    theta = np.arctan2(Y - pos[1], X - pos[0])
    profile = r / np.sqrt(r ** 2 + 2 * xi ** 2)
    return profile * np.exp(1j * charge * theta)


psi = np.sqrt(n0) * vortex_ansatz(X, Y, pos1, charge1) * vortex_ansatz(X, Y, pos2, charge2)
V_ext = 0.5 * 0.02 ** 2 * (X ** 2 + Y ** 2)
exp_K = np.exp(-1j * (hbar * K2 / (2 * m)) * (dt / 2))


def step_gpe(psi):
    psi_k = np.fft.fft2(psi) * exp_K
    psi = np.fft.ifft2(psi_k)
    V_eff = V_ext + g * np.abs(psi) ** 2
    psi *= np.exp(-1j * V_eff * dt / hbar)
    psi_k = np.fft.fft2(psi) * exp_K
    psi = np.fft.ifft2(psi_k)
    return psi


def find_vortex_cores(psi, num_cores=2):
    density = np.abs(psi) ** 2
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
# 3. Pre-computation Phase
# -----------------------------------------------------------------------------
print(f"Pre-computing {total_frames} frames... Please wait.")
history_dens = []
history_phase = []
history_cores = []

for frame in range(total_frames):
    for _ in range(steps_per_frame):
        psi = step_gpe(psi)

    history_dens.append(np.abs(psi) ** 2)
    history_phase.append(np.angle(psi))
    history_cores.append(find_vortex_cores(psi))

    if (frame + 1) % 25 == 0:
        print(f"Computed {frame + 1}/{total_frames} frames")

print("Pre-computation complete. Launching interactive viewer.")

# -----------------------------------------------------------------------------
# 4. Interactive GUI Setup
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))
plt.subplots_adjust(bottom=0.2)  # Make room for slider

im_dens = ax1.imshow(history_dens[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='viridis', vmin=0,
                     vmax=1.2)
ax1.set_title("Condensate Density $|\\psi|^2$")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
fig.colorbar(im_dens, ax=ax1, fraction=0.046, pad=0.04)

im_phase = ax2.imshow(history_phase[0], extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower', cmap='twilight',
                      vmin=-np.pi, vmax=np.pi)
ax2.set_title("Phase Map $\\arg(\\psi)$")
ax2.set_xlabel("x")
fig.colorbar(im_phase, ax=ax2, fraction=0.046, pad=0.04)

core_markers_1, = ax1.plot([], [], 'ro', markersize=6, label='Vortex Cores')
core_markers_2, = ax2.plot([], [], 'white', marker='o', linestyle='', markersize=6)
ax1.legend(loc='upper right')

line_traj1, = ax1.plot([], [], 'r--', alpha=0.6)
line_traj2, = ax1.plot([], [], 'r--', alpha=0.6)

# Time Slider UI
ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
time_slider = Slider(
    ax=ax_slider,
    label='Time Step',
    valmin=0,
    valmax=total_frames - 1,
    valinit=0,
    valfmt='%0.0f'
)


def update(val):
    frame = int(time_slider.val)

    # Update visuals
    im_dens.set_data(history_dens[frame])
    im_phase.set_data(history_phase[frame])

    # Rebuild trajectory up to current frame
    t_cx1, t_cy1, t_cx2, t_cy2 = [], [], [], []
    for f in range(frame + 1):
        cores = history_cores[f]
        if len(cores) >= 2:
            t_cx1.append(cores[0][0])
            t_cy1.append(cores[0][1])
            t_cx2.append(cores[1][0])
            t_cy2.append(cores[1][1])

    # Update markers and lines
    if len(t_cx1) > 0:
        core_markers_1.set_data(t_cx1[-1:], t_cy1[-1:])
        core_markers_2.set_data(t_cx1[-1:], t_cy1[-1:])
        line_traj1.set_data(t_cx1, t_cy1)
        line_traj2.set_data(t_cx2, t_cy2)

    fig.canvas.draw_idle()


time_slider.on_changed(update)

# Initialize frame 0 explicitly
update(0)
plt.show()