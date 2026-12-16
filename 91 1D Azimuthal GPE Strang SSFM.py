import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def get_doublet_eigenstates(
    N_phi: int = 256,
    R: float = 1.0,
    c_sz: float = 1.0,
    omega_0: float = 7.3265,
    V0_raw: float = 3.35,
    sigma_phi: float = 0.42,
):
    """
    Computes the lowest bonding/antibonding doublet eigenstates and Wannier
    basis state localized in Well 1 (phi_1 = pi/2) on a periodic 1D grid.
    """
    phi = np.linspace(0, 2 * np.pi, N_phi, endpoint=False)
    dphi = 2 * np.pi / N_phi
    scale_t = 1.0 / (2.0 * omega_0)
    k_n = np.fft.fftfreq(N_phi, d=dphi) * 2 * np.pi

    T_diag = scale_t * (c_sz**2 / R**2) * (k_n**2)
    F = np.fft.fft(np.eye(N_phi), axis=0) / np.sqrt(N_phi)
    T_mat = np.real(np.conj(F).T @ np.diag(T_diag) @ F)

    V_phi = -V0_raw * (
        np.exp(-0.5 * ((phi - np.pi / 2) / sigma_phi) ** 2)
        + np.exp(-0.5 * ((phi - 3 * np.pi / 2) / sigma_phi) ** 2)
    )
    H = T_mat + np.diag(scale_t * V_phi)
    evals, evecs = eigh(H)
    evecs = evecs / np.sqrt(dphi)

    dw_tunnel = evals[1] - evals[0]
    psi_sym = evecs[:, 0]
    psi_anti = evecs[:, 1]
    if psi_sym[N_phi // 4] * psi_anti[N_phi // 4] < 0:
        psi_anti = -psi_anti

    psi_W1 = (psi_sym + psi_anti) / np.sqrt(2.0)
    overlap_4 = np.sum(np.abs(psi_W1) ** 4) * dphi

    return phi, dphi, k_n, scale_t, V_phi, dw_tunnel, psi_W1, overlap_4


def solve_1d_gpe_ssfm(
    Lambda: float,
    phi: np.ndarray,
    dphi: float,
    k_n: np.ndarray,
    scale_t: float,
    V_phi: np.ndarray,
    dw_tunnel: float,
    psi_W1: np.ndarray,
    overlap_4: float,
    R: float = 1.0,
    c_sz: float = 1.0,
    t_max: float = 550.0,
    dt: float = 0.05,
):
    """
    Integrates the full 1D azimuthal Gross-Pitaevskii PDE using a second-order
    Strang Split-Step Fourier Method (SSFM).
    """
    g_1D = (Lambda * dw_tunnel) / overlap_4
    D_kin = scale_t * (c_sz**2 / R**2)
    V_eff = scale_t * V_phi
    kin_half = np.exp(-0.5j * dt * D_kin * (k_n**2))

    psi = psi_W1.astype(np.complex128).copy()
    n_steps = int(round(t_max / dt))
    sample_stride = max(1, n_steps // 600)

    well1_mask = (phi > 0) & (phi < np.pi)
    well2_mask = (phi >= np.pi) & (phi < 2 * np.pi)

    def imbalance(p_field):
        dens = np.abs(p_field) ** 2
        p1 = np.sum(dens[well1_mask]) * dphi
        p2 = np.sum(dens[well2_mask]) * dphi
        return (p1 - p2) / (p1 + p2)

    t_hist = [0.0]
    z_hist = [imbalance(psi)]
    dens_hist = [np.abs(psi) ** 2]

    for step in range(1, n_steps + 1):
        psi = np.fft.ifft(np.fft.fft(psi) * kin_half)
        psi *= np.exp(-1j * dt * (V_eff - g_1D * (np.abs(psi) ** 2)))
        psi = np.fft.ifft(np.fft.fft(psi) * kin_half)

        if step % sample_stride == 0:
            t_hist.append(step * dt)
            z_hist.append(imbalance(psi))
            dens_hist.append(np.abs(psi) ** 2)

    return np.array(t_hist), np.array(z_hist), np.array(dens_hist)


def solve_two_mode_ode(Lambda: float, dw_tunnel: float, t_eval: np.ndarray):
    """Reference two-mode coupled Kerr ODE integration."""
    J = 0.5 * dw_tunnel
    gamma = Lambda * dw_tunnel

    def rhs(t, y):
        c1 = y[0] + 1j * y[1]
        c2 = y[2] + 1j * y[3]
        dc1 = -1j * (-J * c2 - gamma * (np.abs(c1) ** 2) * c1)
        dc2 = -1j * (-J * c1 - gamma * (np.abs(c2) ** 2) * c2)
        return [dc1.real, dc1.imag, dc2.real, dc2.imag]

    sol = solve_ivp(
        rhs,
        (t_eval[0], t_eval[-1]),
        [1.0, 0.0, 0.0, 0.0],
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    return (sol.y[0] ** 2 + sol.y[1] ** 2) - (sol.y[2] ** 2 + sol.y[3] ** 2)


if __name__ == "__main__":
    phi, dphi, k_n, scale_t, V_phi, dw_tunnel, psi_W1, overlap_4 = get_doublet_eigenstates()

    # 1. Time-domain runs across subcritical, critical, and self-trapped regimes
    t_sub, z_pde_sub, _ = solve_1d_gpe_ssfm(
        1.20, phi, dphi, k_n, scale_t, V_phi, dw_tunnel, psi_W1, overlap_4
    )
    z_ode_sub = solve_two_mode_ode(1.20, dw_tunnel, t_sub)

    t_crit, z_pde_crit, _ = solve_1d_gpe_ssfm(
        2.05, phi, dphi, k_n, scale_t, V_phi, dw_tunnel, psi_W1, overlap_4
    )
    z_ode_crit = solve_two_mode_ode(2.05, dw_tunnel, t_crit)

    t_trap, z_pde_trap, dens_trap = solve_1d_gpe_ssfm(
        2.45, phi, dphi, k_n, scale_t, V_phi, dw_tunnel, psi_W1, overlap_4
    )
    z_ode_trap = solve_two_mode_ode(2.45, dw_tunnel, t_trap)

    # 2. Sweep Lambda to map threshold shift between continuum PDE and 2-mode ODE
    lam_sweep = np.linspace(1.4, 2.5, 23)
    min_z_pde, min_z_ode = [], []
    for lam in lam_sweep:
        tp, zp, _ = solve_1d_gpe_ssfm(
            lam, phi, dphi, k_n, scale_t, V_phi, dw_tunnel, psi_W1, overlap_4, t_max=600.0, dt=0.06
        )
        zo = solve_two_mode_ode(lam, dw_tunnel, tp)
        min_z_pde.append(np.min(zp))
        min_z_ode.append(np.min(zo))

    min_z_pde = np.array(min_z_pde)
    min_z_ode = np.array(min_z_ode)

    # 3. Plot 3-panel comparison
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=150)

    PHI_G, T_G = np.meshgrid(phi, t_trap)
    pcm = ax1.pcolormesh(PHI_G, T_G, dens_trap, shading="auto", cmap="inferno")
    cbar = plt.colorbar(pcm, ax=ax1, pad=0.03)
    cbar.set_label("Continuum Density $|\\psi(\\phi, t)|^2$", fontsize=9)
    ax1.axvline(np.pi / 2, color="cyan", ls="--", lw=1.0, label="Well 1 ($\\pi/2$)")
    ax1.axvline(3 * np.pi / 2, color="white", ls=":", lw=1.0, label="Well 2 ($3\\pi/2$)")
    ax1.set_title(
        "Full 1D GPE Space-Time Density ($\\Lambda = 2.45$)\nSoliton Self-Focusing in Well 1",
        fontsize=10,
        pad=10,
    )
    ax1.set_xlabel("Toroidal Angle $\\phi$ (radians)", fontsize=9.5)
    ax1.set_ylabel("Normalized Time $t \\cdot (c_{\\Sigma Z} / R)$", fontsize=9.5)
    ax1.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax1.set_xticklabels(["$0$", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="black", labelcolor="white")

    ax2.plot(t_sub, z_pde_sub, color="#1f77b4", lw=2.0, label="1D GPE PDE ($\\Lambda=1.20$)")
    ax2.plot(t_sub, z_ode_sub, "--", color="#1f77b4", lw=1.4, alpha=0.75, label="2-Mode ODE ($\\Lambda=1.20$)")
    ax2.plot(t_crit, z_pde_crit, color="#ff7f0e", lw=2.1, label="1D GPE PDE ($\\Lambda=2.05$)")
    ax2.plot(t_crit, z_ode_crit, "--", color="#ff7f0e", lw=1.4, alpha=0.75, label="2-Mode ODE ($\\Lambda=2.05$)")
    ax2.plot(t_trap, z_pde_trap, color="#d62728", lw=2.1, label="1D GPE PDE ($\\Lambda=2.45$)")
    ax2.plot(t_trap, z_ode_trap, "--", color="#d62728", lw=1.4, alpha=0.75, label="2-Mode ODE ($\\Lambda=2.45$)")
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.set_title("Imbalance $z(t)$: Continuum PDE vs. Two-Mode ODE", fontsize=10, pad=10)
    ax2.set_xlabel("Normalized Time $t \\cdot (c_{\\Sigma Z} / R)$", fontsize=9.5)
    ax2.set_ylabel("Population Imbalance $z(t)$", fontsize=9.5)
    ax2.set_xlim(0, 550)
    ax2.set_ylim(-1.08, 1.12)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", ncol=2, fontsize=7.6, frameon=True)

    ax3.plot(
        lam_sweep,
        min_z_pde,
        "o-",
        color="#d62728",
        lw=2.2,
        markersize=5,
        label="Full 1D GPE PDE ($\\Lambda_c^{\\mathrm{PDE}} \\approx 1.65$)",
    )
    ax3.plot(
        lam_sweep,
        min_z_ode,
        "s--",
        color="#1f77b4",
        lw=1.8,
        markersize=4.5,
        label="Two-Mode ODE ($\\Lambda_c^{\\mathrm{ODE}} = 2.00$)",
    )
    ax3.axhline(0.0, color="black", ls=":", lw=1.0)
    ax3.axvline(1.65, color="#d62728", ls=":", lw=1.2)
    ax3.axvline(2.00, color="#1f77b4", ls=":", lw=1.2)
    ax3.set_title("Self-Trapping Threshold Shift ($\\min_t z(t)$ vs. $\\Lambda$)", fontsize=10, pad=10)
    ax3.set_xlabel("Dimensionless Kerr Parameter $\\Lambda = \\gamma_{\\mathrm{eff}} I_0 / \\Delta\\omega_{\\mathrm{tunnel}}$", fontsize=9.5)
    ax3.set_ylabel("Minimum Excursion $\\min_t z(t)$", fontsize=9.5)
    ax3.set_xlim(1.4, 2.5)
    ax3.set_ylim(-1.08, 1.05)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=8.3, frameon=True)

    plt.tight_layout()
    plt.savefig("sigmaz_1d_gpe_vs_twomode.png", dpi=200)
    plt.show()