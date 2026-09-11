import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# --- Grid & Physical Parameters ---
Nx, Ny = 128, 128
Lx, Ly = 20.0, 20.0
dx, dy = Lx / Nx, Ly / Ny
dt = 0.002
steps = 2000
gamma_damping = 0.08

hbar, m0 = 1.0, 1.0
g_self, g_c = 0.8, 0.5
rho_0 = 1.0
lame_lambda, lame_mu = 1.2, 0.8

# Grids and Wavevectors
x = np.linspace(-Lx / 2, Lx / 2, Nx, endpoint=False)
y = np.linspace(-Ly / 2, Ly / 2, Ny, endpoint=False)
X, Y = np.meshgrid(x, y)

kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
KX, KY = np.meshgrid(kx, ky)
K2 = KX ** 2 + KY ** 2

kinetic_phase_operator = np.exp(-1j * (hbar * K2 / (2 * m0)) * dt)


def spectral_grad(f):
    f_hat = np.fft.fft2(f)
    return np.real(np.fft.ifft2(1j * KX * f_hat)), np.real(np.fft.ifft2(1j * KY * f_hat))


def spectral_div(fx, fy):
    return np.real(np.fft.ifft2(1j * KX * np.fft.fft2(fx) + 1j * KY * np.fft.fft2(fy)))


def spectral_laplacian(f):
    return np.real(np.fft.ifft2(-K2 * np.fft.fft2(f)))


# --- Distance Sweep Parameters ---
d_values = np.linspace(2.0, 12.0, 11)  # Inter-well separation from d = 2.0 to 12.0
dominant_omegas = []

mid_x_idx, mid_y_idx = Nx // 2, Ny // 2
window = np.hanning(steps)
freqs = np.fft.rfftfreq(steps, d=dt)
omegas = 2 * np.pi * freqs

print("Starting Parameter Sweep across Inter-Well Distance d...")

for d in d_values:
    # Set symmetric well positions at x = -d/2 and x = +d/2
    R_A, R_B = np.array([-d / 2.0, 0.0]), np.array([d / 2.0, 0.0])
    sigma = 1.2
    V_pin = -3.0 * (np.exp(-((X - R_A[0]) ** 2 + (Y - R_A[1]) ** 2) / (2 * sigma ** 2)) +
                    np.exp(-((X - R_B[0]) ** 2 + (Y - R_B[1]) ** 2) / (2 * sigma ** 2)))

    # Reset Fields
    np.random.seed(42)  # Fixed seed for consistent initial perturbations across runs
    psi = np.sqrt(rho_0) * np.exp(1j * 0.1 * np.random.randn(Ny, Nx))
    ux, uy = np.zeros((Ny, Nx)), np.zeros((Ny, Nx))
    vx, vy = np.zeros((Ny, Nx)), np.zeros((Ny, Nx))

    strain_history = np.zeros(steps)

    # Time Evolution Loop
    for t in range(steps):
        tr_strain = spectral_div(ux, uy)
        strain_history[t] = tr_strain[mid_y_idx, mid_x_idx]

        # Split-Operator Strang Step
        V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * tr_strain
        psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

        psi_hat = np.fft.fft2(psi)
        psi_hat *= kinetic_phase_operator
        psi = np.fft.ifft2(psi_hat)

        V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * tr_strain
        psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

        # Elastic Step
        density = np.abs(psi) ** 2
        grad_rho_x, grad_rho_y = spectral_grad(density)
        div_u = spectral_div(ux, uy)
        grad_div_ux, grad_div_uy = spectral_grad(div_u)
        lap_ux, lap_uy = spectral_laplacian(ux), spectral_laplacian(uy)

        ax = ((lame_lambda + lame_mu) * grad_div_ux + lame_mu * lap_ux - g_c * grad_rho_x) / rho_0 - gamma_damping * vx
        ay = ((lame_lambda + lame_mu) * grad_div_uy + lame_mu * lap_uy - g_c * grad_rho_y) / rho_0 - gamma_damping * vy

        vx += dt * ax
        vy += dt * ay
        ux += dt * vx
        uy += dt * vy

    # FFT Spectral Analysis
    windowed_strain = (strain_history - np.mean(strain_history)) * window
    power_spectrum = np.abs(np.fft.rfft(windowed_strain)) ** 2

    # Extract Primary Peak
    peaks, _ = find_peaks(power_spectrum, height=np.max(power_spectrum) * 0.05, distance=10)
    if len(peaks) > 0:
        primary_omega = omegas[peaks[0]]
    else:
        primary_omega = omegas[np.argmax(power_spectrum)]

    dominant_omegas.append(primary_omega)
    print(f"Distance d = {d:.2f} -> Dominant Resonance omega = {primary_omega:.3f} rad/s")

# --- Dispersion Curve Plotting ---
plt.figure(figsize=(8, 5))
plt.plot(d_values, dominant_omegas, 'o-', color='tab:purple', lw=2, markersize=7, label=r'Simulated $\omega(d)$')
plt.title(r'Elastoresonant Dispersion Relation $\omega(d)$ vs Inter-Well Distance')
plt.xlabel(r'Inter-Well Separation $d$')
plt.ylabel(r'Primary Resonant Frequency $\omega$ (rad/s)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()