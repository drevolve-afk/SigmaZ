import numpy as np
from scipy.linalg import eigvals
from scipy.special import jn_zeros
import matplotlib.pyplot as plt


def solve_complex_wavenumber(
    omega: float,
    m_max: int = 5,
    R: float = 1.0,
    r: float = 0.30,
    R_eff: float = 0.28,
    p_radial: int = 1,
    c_sz: float = 1.0,
    iota_0: float = 0.35,
    omega_res: float = 0.45,
    g_res: float = 0.15,
) -> np.ndarray:
    """
    Inverts the modified Maxwell dispersion relation at fixed real frequency `omega`
    to solve for complex toroidal wavenumbers k_phi = n / R via quadratic eigenvalue
    linearization: (k_phi^2 A2 + k_phi A1 + A0) c = 0.
    """
    eps = r / R
    m_modes = np.arange(-m_max, m_max + 1)
    num_m = len(m_modes)
    dim = 2 * num_m
    alpha_p = jn_zeros(0, p_radial)[-1]

    A2 = np.zeros((dim, dim), dtype=np.complex128)
    A1 = np.zeros((dim, dim), dtype=np.complex128)
    A0 = np.zeros((dim, dim), dtype=np.complex128)

    for idx, m in enumerate(m_modes):
        ip, im = 2 * idx, 2 * idx + 1
        k_perp2 = (m / r)**2 + (alpha_p / R_eff)**2 - 1.0 / (4.0 * R**2)
        k_eff = np.sqrt(max(k_perp2 + (iota_0 * m / r)**2, 1e-10))

        # k_phi^2 coefficient: c_sz^2
        A2[ip, ip] = c_sz**2
        A2[im, im] = c_sz**2

        # k_phi^1 coefficient: rotational transform + spatial resonance gradient coupling
        A1[ip, ip] = -2.0 * (c_sz**2) * iota_0 * (m / r)
        A1[im, im] = -2.0 * (c_sz**2) * iota_0 * (m / r)
        A1[ip, im] = 1j * (c_sz**2) * g_res
        A1[im, ip] = -1j * (c_sz**2) * g_res

        # k_phi^0 constant term: radial pinning + chiral drift splitting - omega^2
        base_0 = (c_sz**2) * ((iota_0 * m / r)**2 + k_perp2) - omega**2
        A0[ip, ip] = base_0 - omega * c_sz * omega_res * k_eff
        A0[im, im] = base_0 + omega * c_sz * omega_res * k_eff
        A0[ip, im] = -1j * (c_sz**2) * g_res * iota_0 * (m / r)
        A0[im, ip] = 1j * (c_sz**2) * g_res * iota_0 * (m / r)

        # Off-diagonal toroidicity coupling M_{m, m+/-1}
        if idx + 1 < num_m:
            m_next = m_modes[idx + 1]
            c_0 = 0.5 * eps * (c_sz**2) * (
                abs(m * m_next) / (r**2) + 0.5 * (alpha_p / R_eff)**2
            )
            c_2 = 0.5 * eps * (c_sz**2)
            for h in (0, 1):
                A2[2 * idx + h, 2 * (idx + 1) + h] = c_2
                A2[2 * (idx + 1) + h, 2 * idx + h] = c_2
                A0[2 * idx + h, 2 * (idx + 1) + h] = c_0
                A0[2 * (idx + 1) + h, 2 * idx + h] = c_0

    A2_inv = np.linalg.inv(A2)
    comp = np.block([
        [-A2_inv @ A1, -A2_inv @ A0],
        [np.eye(dim, dtype=np.complex128), np.zeros((dim, dim), dtype=np.complex128)],
    ])
    return eigvals(comp)


if __name__ == "__main__":
    omega_grid = np.linspace(6.35, 7.75, 360)
    global_min_im = []
    hybrid_im = []
    hybrid_re = []

    for om in omega_grid:
        k_vals = solve_complex_wavenumber(omega=om)
        im_abs = np.abs(np.imag(k_vals))
        global_min_im.append(np.min(im_abs))

        # Isolate the hybridized m = +/-1 branch near Re(k_phi) ~ 0
        near_zero = k_vals[np.abs(np.real(k_vals)) < 1.5]
        if len(near_zero) > 0:
            idx_sub = np.argmin(np.abs(np.imag(near_zero)))
            hybrid_im.append(np.abs(np.imag(near_zero[idx_sub])))
            hybrid_re.append(np.abs(np.real(near_zero[idx_sub])))
        else:
            hybrid_im.append(np.nan)
            hybrid_re.append(np.nan)

    global_min_im = np.array(global_min_im)
    hybrid_im = np.array(hybrid_im)
    hybrid_re = np.array(hybrid_re)

    # Spatial evanescent decay length L_decay / R = 1 / |Im(k_phi * R)|
    decay_global = np.where(global_min_im > 1e-3, 1.0 / global_min_im, np.nan)
    decay_hybrid = np.where(hybrid_im > 1e-3, 1.0 / hybrid_im, np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel 1: Complex wavenumber trajectories Re(k_phi) and Im(k_phi) vs omega
    ax1.axvspan(
        6.35, 6.595, color="#d62728", alpha=0.12, label="Complete Cutoff Gap ($\\omega < \\omega_{c,0}$)"
    )
    ax1.axvspan(
        7.284, 7.525, color="#ff7f0e", alpha=0.16, label="Avoided-Crossing Hybrid Gap $[7.284, 7.525]$"
    )

    ax1.plot(
        omega_grid, global_min_im, color="#d62728", lw=2.2, label="Global Min $|\\mathrm{Im}(k_\\phi R)|$ (Cutoff)"
    )
    ax1.plot(
        omega_grid, hybrid_im, color="#1f77b4", lw=2.2, label="Hybrid Branch $|\\mathrm{Im}(k_\\phi R)|$ ($m=\\pm 1$)"
    )
    ax1.plot(
        omega_grid, hybrid_re, "--", color="#2ca02c", lw=1.6, label="Hybrid Branch $|\\mathrm{Re}(k_\\phi R)|$"
    )

    ax1.set_title("Inverse Dispersion: Complex Toroidal Wavenumber $k_\\phi(\\omega)$", fontsize=11, pad=10)
    ax1.set_xlabel("Normalized Excitation Frequency $\\omega / (c_{\\Sigma Z} R^{-1})$", fontsize=10)
    ax1.set_ylabel("Dimensionless Wavenumber $|k_\\phi R|$", fontsize=10)
    ax1.set_xlim(omega_grid[0], omega_grid[-1])
    ax1.set_ylim(-0.05, 1.85)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Panel 2: Spatial evanescent decay length L_decay / R
    ax2.axvspan(6.35, 6.595, color="#d62728", alpha=0.12)
    ax2.axvspan(7.284, 7.525, color="#ff7f0e", alpha=0.16)

    ax2.plot(omega_grid, decay_global, color="#d62728", lw=2.2, label="Below Fundamental Cutoff ($\\omega < 6.595$)")
    ax2.plot(omega_grid, decay_hybrid, color="#1f77b4", lw=2.2, label="Inside Avoided Crossing ($[7.284, 7.525]$)")

    gap_mask = (omega_grid >= 7.285) & (omega_grid <= 7.524)
    idx_min_l = np.nanargmin(decay_hybrid[gap_mask])
    om_peak = omega_grid[gap_mask][idx_min_l]
    l_min = decay_hybrid[gap_mask][idx_min_l]
    ax2.plot(om_peak, l_min, "ko", markersize=6)
    ax2.annotate(
        f"Max Confinement:\n$L_{{\\mathrm{{decay}}}} \\approx {l_min:.2f}\\,R$ at $\\omega={om_peak:.2f}$",
        xy=(om_peak, l_min),
        xytext=(om_peak - 0.36, l_min + 2.2),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9),
    )

    ax2.axhline(2.0 * np.pi, color="purple", ls="--", lw=1.2, label="Full Torus Circumference $2\\pi R$")
    ax2.set_title("Spatial Evanescent Decay Length $L_{\\mathrm{decay}} / R$ of Trapped Modes", fontsize=11, pad=10)
    ax2.set_xlabel("Normalized Excitation Frequency $\\omega / (c_{\\Sigma Z} R^{-1})$", fontsize=10)
    ax2.set_ylabel("Decay Length $L_{\\mathrm{decay}} / R = |\\mathrm{Im}(k_\\phi R)|^{-1}$", fontsize=10)
    ax2.set_xlim(omega_grid[0], omega_grid[-1])
    ax2.set_ylim(0.0, 9.0)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    plt.tight_layout()
    plt.savefig("sigmaz_evanescent_decay.png", dpi=200)
    plt.show()