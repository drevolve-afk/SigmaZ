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

# Calculate Analytical Matrix Longitudinal Sound Speed c_s
c_s = np.sqrt((lame_lambda + 2 * lame_mu) / rho_0)
print(f"Calculated Substrate Longitudinal Sound Speed c_s = {c_s:.4f}")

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


# --- Distance Sweep ---
d_values = np.linspace(2.0, 12.0, 11)
dominant_omegas = []

mid_x_idx, mid_y_idx = Nx // 2, Ny // 2
window = np.hanning(steps)
freqs = np.fft.rfftfreq(steps, d=dt)
omegas = 2 * np.pi * freqs

for d in d_values:
    R_A, R_B = np.array([-d / 2.0, 0.0]), np.array([d / 2.0, 0.0])
    sigma = 1.2
    V_pin = -3.0 * (np.exp(-((X - R_A[0]) ** 2 + (Y - R_A[1]) ** 2) / (2 * sigma ** 2)) +
                    np.exp(-((X - R_B[0]) ** 2 + (Y - R_B[1]) ** 2) / (2 * sigma ** 2)))

    np.random.seed(42)
    psi = np.sqrt(rho_0) * np.exp(1j * 0.1 * np.random.randn(Ny, Nx))
    ux, uy = np.zeros((Ny, Nx)), np.zeros((Ny, Nx))
    vx, vy = np.zeros((Ny, Nx)), np.zeros((Ny, Nx))

    strain_history = np.zeros(steps)

    for t in range(steps):
        tr_strain = spectral_div(ux, uy)
        strain_history[t] = tr_strain[mid_y_idx, mid_x_idx]

        V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * tr_strain
        psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

        psi_hat = np.fft.fft2(psi)
        psi_hat *= kinetic_phase_operator
        psi = np.fft.ifft2(psi_hat)

        V_eff = V_pin + g_self * np.abs(psi) ** 2 + g_c * tr_strain
        psi *= np.exp(-1j * (V_eff / hbar) * (dt / 2.0))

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

    windowed_strain = (strain_history - np.mean(strain_history)) * window
    power_spectrum = np.abs(np.fft.rfft(windowed_strain)) ** 2

    peaks, _ = find_peaks(power_spectrum, height=np.max(power_spectrum) * 0.05, distance=10)
    primary_omega = omegas[peaks[0]] if len(peaks) > 0 else omegas[np.argmax(power_spectrum)]
    dominant_omegas.append(primary_omega)

# --- Analytical Cavity Wave Comparison ---
d_cont = np.linspace(2.0, 12.0, 200)
omega_cavity_1 = (1 * np.pi * c_s) / d_cont  # Fundamental cavity mode
omega_cavity_2 = (2 * np.pi * c_s) / d_cont  # 2nd harmonic cavity mode

plt.figure(figsize=(9, 5.5))
plt.plot(d_values, dominant_omegas, 'o-', color='tab:purple', lw=2.5, markersize=8, label=r'Simulated $\omega(d)$')
plt.plot(d_cont, omega_cavity_1, '--', color='tab:gray', alpha=0.7, label=r'Cavity Mode $n=1$ ($\omega = \pi c_s / d$)')
plt.plot(d_cont, omega_cavity_2, ':', color='tab:red', alpha=0.7, label=r'Cavity Mode $n=2$ ($\omega = 2\pi c_s / d$)')

plt.axhline(y=np.pi * c_s / (Lx / 2), color='blue', linestyle='-.', alpha=0.5, label=r'Domain Bound Mode ($L_x/2$)')

plt.title(f'Elastoresonant Dispersion vs Sound Speed ($c_s = {c_s:.3f}$)')
plt.xlabel(r'Inter-Well Separation $d$')
plt.ylabel(r'Primary Resonant Frequency $\omega$ (rad/s)')
plt.ylim(0, 5.0)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()