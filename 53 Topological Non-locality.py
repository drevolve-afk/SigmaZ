import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# --- Grid and Simulation Parameters ---
Nx, Ny = 128, 128
Lx, Ly = 20.0, 20.0
dx, dy = Lx / Nx, Ly / Ny
dt = 0.002  # Stable under Split-Operator Spectral Scheme
steps = 3000  # Total timesteps
gamma_damping = 0.08  # Mechanical damping for lattice displacement field

# Physical Constants (Normalized)
hbar = 1.0
m0 = 1.0
g_self = 0.8
g_c = 0.5  # Elastoresonant coupling constant
rho_0 = 1.0
lame_lambda = 1.2
lame_mu = 0.8

# Spatial Grids
x = np.linspace(-Lx / 2, Lx / 2, Nx, endpoint=False)
y = np.linspace(-Ly / 2, Ly / 2, Ny, endpoint=False)
X, Y = np.meshgrid(x, y)

# Fourier Space Wavevectors
kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
KX, KY = np.meshgrid(kx, ky)
K2 = KX ** 2 + KY ** 2

# Exact Phase Phase Operator for Kinetic Step in Fourier Space
kinetic_phase_operator = np.exp(-1j * (hbar * K2 / (2 * m0)) * dt)

# --- Pinning Wells Configuration ---
R_A, R_B = np.array([-4.0, 0.0]), np.array([4.0, 0.0])
sigma = 1.2
V_pin = -3.0 * (np.exp(-((X - R_A[0]) ** 2 + (Y - R_A[1]) ** 2) / (2 * sigma ** 2)) +
                np.exp(-((X - R_B[0]) ** 2 + (Y - R_B[1]) ** 2) / (2 * sigma ** 2)))

# --- Field Initialization ---
# Initial macroscopic condensate order parameter
psi = np.sqrt(rho_0) * np.exp(1j * 0.1 * np.random.randn(Ny, Nx))

# Elastic displacement field (u) and velocity field (v)
ux, uy = np.zeros((Ny, Nx)), np.zeros((Ny, Nx))
vx, vy = np.zeros((Ny, Nx)), np.zeros((Ny, Nx))

# Midpoint Probe Index (x=0, y=0)
mid_x_idx, mid_y_idx = Nx // 2, Ny // 2
strain_probe_history = np.zeros(steps)


# --- Spectral Derivative Helper Functions ---
def spectral_grad(f):
    """Computes spatial gradients exactly via FFT."""
    f_hat = np.fft.fft2(f)
    df_dx = np.real(np.fft.ifft2(1j * KX * f_hat))
    df_dy = np.real(np.fft.ifft2(1j * KY * f_hat))
    return df_dx, df_dy


def spectral_div(fx, fy):
    """Computes vector field divergence exactly via FFT."""
    fx_hat = np.fft.fft2(fx)
    fy_hat = np.fft.fft2(fy)
    return np.real(np.fft.ifft2(1j * KX * fx_hat + 1j * KY * fy_hat))


def spectral_laplacian(f):
    """Computes spatial Laplacian exactly via FFT."""
    f_hat = np.fft.fft2(f)
    return np.real(np.fft.ifft2(-K2 * f_hat))


# --- Time Integration Loop ---
for t in range(steps):
    # 1. Compute Elastic Strain Trace: Tr(e) = div(u)
    tr_strain = spectral_div(ux, uy)
    strain_probe_history[t] = tr_strain[mid_y_idx, mid_x_idx]

    # 2. Split-Operator Spectral Step (Strang Splitting for Psi)
    # Step A: Half-step potential evolution in real space
    V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * tr_strain
    psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

    # Step B: Full-step kinetic evolution in Fourier space
    psi_hat = np.fft.fft2(psi)
    psi_hat *= kinetic_phase_operator
    psi = np.fft.ifft2(psi_hat)

    # Step C: Half-step potential evolution in real space
    V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * tr_strain
    psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

    # 3. Lattice Displacement Wave Evolution
    density = np.abs(psi) ** 2
    grad_rho_x, grad_rho_y = spectral_grad(density)

    div_u = spectral_div(ux, uy)
    grad_div_ux, grad_div_uy = spectral_grad(div_u)

    lap_ux = spectral_laplacian(ux)
    lap_uy = spectral_laplacian(uy)

    # Accelerations incorporating spectral elasticity and damping
    ax = ((lame_lambda + lame_mu) * grad_div_ux + lame_mu * lap_ux - g_c * grad_rho_x) / rho_0 - gamma_damping * vx
    ay = ((lame_lambda + lame_mu) * grad_div_uy + lame_mu * lap_uy - g_c * grad_rho_y) / rho_0 - gamma_damping * vy

    # Velocity Verlet Update
    vx += dt * ax
    vy += dt * ay
    ux += dt * vx
    uy += dt * vy

# --- Post-Processing: FFT Resonance Extraction ---
window = np.hanning(steps)
windowed_strain = (strain_probe_history - np.mean(strain_probe_history)) * window

fft_spectrum = np.fft.rfft(windowed_strain)
freqs = np.fft.rfftfreq(steps, d=dt)
omegas = 2 * np.pi * freqs
power_spectrum = np.abs(fft_spectrum) ** 2

peaks, _ = find_peaks(power_spectrum, height=np.max(power_spectrum) * 0.03, distance=15)
dominant_omegas = omegas[peaks]

# --- Visualization ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

time_axis = np.arange(steps) * dt
axes[0].plot(time_axis, strain_probe_history, color='tab:blue', lw=1.2)
axes[0].set_title(r'Spectral Midpoint Strain Trace $\mathrm{Tr}(\varepsilon^e)$')
axes[0].set_xlabel('Time $t$')
axes[0].set_ylabel(r'$\mathrm{Tr}(\varepsilon^e)$')
axes[0].grid(True, alpha=0.3)

axes[1].semilogy(omegas, power_spectrum, color='tab:red', lw=1.5)
axes[1].plot(omegas[peaks], power_spectrum[peaks], 'x', color='black', markersize=8, markeredgewidth=2)

for p_idx in peaks:
    axes[1].annotate(f'{omegas[p_idx]:.2f} rad/s',
                     (omegas[p_idx], power_spectrum[p_idx]),
                     textcoords="offset points", xytext=(0, 8), ha='center', fontsize=9)

axes[1].set_xlim(0, 30)
axes[1].set_title(r'Spectral Elastoresonant Eigenfrequencies')
axes[1].set_xlabel(r'Angular Frequency $\omega$ (rad/s)')
axes[1].set_ylabel('Power Spectral Density')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("Extracted Elastoresonant Eigenfrequencies (omega):", np.round(dominant_omegas, 3))