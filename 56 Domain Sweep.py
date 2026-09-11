import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# --- Physical Constants ---
hbar, m0 = 1.0, 1.0
g_self, g_c = 0.8, 0.5
rho_0 = 1.0
lame_lambda, lame_mu = 1.2, 0.8

# Matrix Sound Speed
c_s = np.sqrt((lame_lambda + 2 * lame_mu) / rho_0)

# --- Sweep Setup for Large Distances ---
# Logarithmic spacing from d = 10 to d = 1000 (15 sample points)
d_values = np.logspace(1, 3, 15)
dominant_omegas = []

dt = 0.005  # Optimized timestep for large spatial domain
steps = 2000
gamma_damping = 0.05

print(f"Running High-Speed Sweep for d in [{d_values[0]:.1f}, {d_values[-1]:.1f}]...")

for d in d_values:
    # Dynamically scale domain length to prevent boundary reflections
    Lx = 1.4 * d
    Nx = 1024  # Fixed 1D grid resolution for high execution speed
    dx = Lx / Nx

    x = np.linspace(-Lx / 2, Lx / 2, Nx, endpoint=False)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)

    # 1D Split-Operator Kinetic Phase Operator
    kinetic_phase = np.exp(-1j * (hbar * kx ** 2 / (2 * m0)) * dt)

    # Well Potential (Localized Gaussian Pinheads)
    sigma = 1.5
    V_pin = -3.0 * (np.exp(-(x + d / 2) ** 2 / (2 * sigma ** 2)) + np.exp(-(x - d / 2) ** 2 / (2 * sigma ** 2)))

    # Initialize Fields
    np.random.seed(42)
    psi = np.sqrt(rho_0) * np.exp(1j * 0.05 * np.random.randn(Nx))
    u = np.zeros(Nx)
    v = np.zeros(Nx)

    strain_history = np.zeros(steps)
    mid_idx = Nx // 2

    # Optimized 1D Time Evolution Loop
    for t in range(steps):
        # Strain Trace = du/dx (Computed via Spectral FFT)
        strain = np.real(np.fft.ifft(1j * kx * np.fft.fft(u)))
        strain_history[t] = strain[mid_idx]

        # Split-Operator Step for Psi
        V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * strain
        psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

        psi_hat = np.fft.fft(psi)
        psi_hat *= kinetic_phase
        psi = np.fft.ifft(psi_hat)

        V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * strain
        psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

        # Elastic Wave Step
        density = np.abs(psi) ** 2
        grad_rho = np.real(np.fft.ifft(1j * kx * np.fft.fft(density)))
        grad2_u = np.real(np.fft.ifft(-kx ** 2 * np.fft.fft(u)))

        # Acceleration
        a = (c_s ** 2 * grad2_u - g_c * grad_rho) / rho_0 - gamma_damping * v
        v += dt * a
        u += dt * v

    # Spectral Extraction
    windowed_strain = (strain_history - np.mean(strain_history)) * np.hanning(steps)
    freqs = np.fft.rfftfreq(steps, d=dt)
    omegas = 2 * np.pi * freqs
    power = np.abs(np.fft.rfft(windowed_strain)) ** 2

    peaks, _ = find_peaks(power, height=np.max(power) * 0.05, distance=5)
    primary_omega = omegas[peaks[0]] if len(peaks) > 0 else omegas[np.argmax(power)]
    dominant_omegas.append(primary_omega)

# --- Log-Log Plotting across Distance Scales ---
plt.figure(figsize=(9, 5.5))
plt.loglog(d_values, dominant_omegas, 's-', color='tab:purple', lw=2.5, markersize=7, label=r'Simulated $\omega(d)$')

# Theoretical Asymptotic Curves
d_cont = np.logspace(1, 3, 200)
plt.loglog(d_cont, (np.pi * c_s) / d_cont, '--', color='tab:gray', label=r'Acoustic Limit $\omega = \frac{\pi c_s}{d}$')

plt.title(r'Long-Range Elastoresonant Dispersion ($d = 10^1$ to $10^3$)')
plt.xlabel(r'Inter-Well Distance $d$ (log scale)')
plt.ylabel(r'Resonant Frequency $\omega$ (rad/s, log scale)')
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()