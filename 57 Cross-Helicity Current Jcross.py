import numpy as np
from scipy.fft import fftn, ifftn, fftfreq
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. Grid & Physical Parameters
# -----------------------------------------------------------------------------
N = 64  # Spatial resolution (N x N x N)
L = 10.0  # Domain size
dx = L / N
dt = 0.001  # Time step
steps = 500  # Total time steps

qm_m0 = 1.0  # Charge-to-mass ratio (q_m / m_0)
henth_0 = 1.0  # Baseline enthalpy

# Coordinate grids
x = np.linspace(0, L, N, endpoint=False)
X, Y, Z = np.meshgrid(x, x, x, indexing='ij')

# Wavevector setup (Fourier space)
k_1d = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kx, ky, kz = np.meshgrid(k_1d, k_1d, k_1d, indexing='ij')
k2 = kx ** 2 + ky ** 2 + kz ** 2
k2[0, 0, 0] = 1.0  # Avoid division by zero at DC component

# Dealiasing mask (2/3 rule)
k_max = k_1d.max() * (2.0 / 3.0)
dealias_mask = (np.abs(kx) < k_max) & (np.abs(ky) < k_max) & (np.abs(kz) < k_max)


# -----------------------------------------------------------------------------
# 2. Spectral Helper Functions
# -----------------------------------------------------------------------------
def curl_spectral(Fx, Fy, Fz):
    """Computes spatial curl in Fourier space."""
    Fx_hat, Fy_hat, Fz_hat = fftn(Fx), fftn(Fy), fftn(Fz)

    curl_x_hat = 1j * (ky * Fz_hat - kz * Fy_hat)
    curl_y_hat = 1j * (kz * Fx_hat - kx * Fz_hat)
    curl_z_hat = 1j * (kx * Fy_hat - ky * Fx_hat)

    return np.real(ifftn(curl_x_hat)), np.real(ifftn(curl_y_hat)), np.real(ifftn(curl_z_hat))


def compute_cross_helicity(vx, vy, vz, Ax, Ay, Az):
    """Integrates cross-helicity density over the 3D volume."""
    h_cross = vx * Ax + vy * Ay + vz * Az
    return np.sum(h_cross) * (dx ** 3)


# -----------------------------------------------------------------------------
# 3. Initial Conditions (Knotted Field Profile)
# -----------------------------------------------------------------------------
# Velocity field v (Vortical state)
vx = np.sin(2 * np.pi * Y / L) + np.cos(2 * np.pi * Z / L)
vy = np.sin(2 * np.pi * Z / L) + np.cos(2 * np.pi * X / L)
vz = np.sin(2 * np.pi * X / L) + np.cos(2 * np.pi * Y / L)

# Vector potential A_mag
Ax = np.cos(2 * np.pi * Y / L)
Ay = np.sin(2 * np.pi * Z / L)
Az = np.sin(2 * np.pi * X / L)


# -----------------------------------------------------------------------------
# 4. Spectral Time Integration (RK2)
# -----------------------------------------------------------------------------
def compute_rhs(vx, vy, vz, Ax, Ay, Az):
    # Compute magnetic field components B = curl(A) in real space via spectral curl
    Bx, By, Bz = curl_spectral(Ax, Ay, Az)

    # Lorentz / Induction force term: v x B
    v_cross_B_x = vy * Bz - vz * By
    v_cross_B_y = vz * Bx - vx * Bz
    v_cross_B_z = vx * By - vy * Bx

    # Non-linear advection in rotational form: (v . grad)v = curl(v) x v + 0.5 * grad(|v|^2)
    wx, wy, wz = curl_spectral(vx, vy, vz)
    adv_x = wy * vz - wz * vy
    adv_y = wz * vx - wx * vz
    adv_z = wx * vy - wy * vx

    # Velocity field RHS (Acceleration)
    dvx_dt = adv_x + qm_m0 * v_cross_B_x
    dvy_dt = adv_y + qm_m0 * v_cross_B_y
    dvz_dt = adv_z + qm_m0 * v_cross_B_z

    # Conservative Vector Potential RHS: dA/dt = -E_mag = v x B (Coulomb Gauge)
    # Replaces the ad-hoc -0.1*A damping term with exact Lorentz-driven induction
    dAx_dt = v_cross_B_x
    dAy_dt = v_cross_B_y
    dAz_dt = v_cross_B_z

    # Apply Orszag 2/3 dealiasing mask in Fourier space
    dvx_hat = fftn(dvx_dt) * dealias_mask
    dvy_hat = fftn(dvy_dt) * dealias_mask
    dvz_hat = fftn(dvz_dt) * dealias_mask

    dAx_hat = fftn(dAx_dt) * dealias_mask
    dAy_hat = fftn(dAy_dt) * dealias_mask
    dAz_hat = fftn(dAz_dt) * dealias_mask

    return (np.real(ifftn(dvx_hat)), np.real(ifftn(dvy_hat)), np.real(ifftn(dvz_hat)),
            np.real(ifftn(dAx_hat)), np.real(ifftn(dAy_hat)), np.real(ifftn(dAz_hat)))


# Main simulation loop
helicity_history = []
time_points = []

print("Running spectral cross-helicity tracking...")
for step in range(steps):
    t = step * dt
    H_curr = compute_cross_helicity(vx, vy, vz, Ax, Ay, Az)
    helicity_history.append(H_curr)
    time_points.append(t)

    # RK2 Step
    dvx1, dvy1, dvz1, dAx1, dAy1, dAz1 = compute_rhs(vx, vy, vz, Ax, Ay, Az)

    vx_mid = vx + 0.5 * dt * dvx1
    vy_mid = vy + 0.5 * dt * dvy1
    vz_mid = vz + 0.5 * dt * dvz1
    Ax_mid = Ax + 0.5 * dt * dAx1
    Ay_mid = Ay + 0.5 * dt * dAy1
    Az_mid = Az + 0.5 * dt * dAz1

    dvx2, dvy2, dvz2, dAx2, dAy2, dAz2 = compute_rhs(vx_mid, vy_mid, vz_mid, Ax_mid, Ay_mid, Az_mid)

    vx += dt * dvx2
    vy += dt * dvy2
    vz += dt * dvz2
    Ax += dt * dAx2
    Ay += dt * dAy2
    Az += dt * dAz2

# -----------------------------------------------------------------------------
# 5. Output Results
# -----------------------------------------------------------------------------
helicity_history = np.array(helicity_history)
relative_error = np.abs(helicity_history - helicity_history[0]) / np.abs(helicity_history[0])

print(f"Initial Cross-Helicity H_cross(0): {helicity_history[0]:.6e}")
print(f"Final Cross-Helicity H_cross(T):   {helicity_history[-1]:.6e}")
print(f"Max Relative Drift:                {np.max(relative_error):.4e}")

plt.figure(figsize=(8, 4))
plt.plot(time_points, helicity_history / helicity_history[0], 'b-', linewidth=1.5)
plt.xlabel("Time $t$")
plt.ylabel(r"$\mathcal{H}_{\mathrm{cross}}(t) \,/\, \mathcal{H}_{\mathrm{cross}}(0)$")
plt.title(r"Conservation of Axionic Cross-Helicity $\partial_\mu J^\mu_{\mathrm{cross}} = 0$")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()