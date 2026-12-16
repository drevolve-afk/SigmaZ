import numpy as np
from scipy.linalg import eig, eigvals
from scipy.special import j0, j1, jn_zeros
import matplotlib.pyplot as plt


def build_toroidal_companion(
    n: float,
    m_max: int = 5,
    R: float = 1.0,
    r: float = 0.30,
    R_eff: float = 0.28,
    p_radial: int = 1,
    c_sz: float = 1.0,
    iota_0: float = 0.35,
    omega_res: float = 0.45,
    g_res: float = 0.15,
    include_toroidicity: bool = True,
):
    """Builds the linearized companion matrix for the modified Maxwell QEP."""
    eps = (r / R) if include_toroidicity else 0.0
    m_modes = np.arange(-m_max, m_max + 1)
    num_m = len(m_modes)
    dim = 2 * num_m
    alpha_p = jn_zeros(0, p_radial)[-1]

    K0 = np.zeros((dim, dim), dtype=np.complex128)
    C1 = np.zeros((dim, dim), dtype=np.complex128)

    for idx, m in enumerate(m_modes):
        k_par = (n / R) - iota_0 * (m / r)
        curvature_shift = (1.0 / (4.0 * R**2)) if include_toroidicity else 0.0
        k2 = k_par**2 + (m / r)**2 + (alpha_p / R_eff)**2 - curvature_shift
        k_eff = np.sqrt(max(k2, 1e-10))

        ip, im = 2 * idx, 2 * idx + 1
        K0[ip, ip] = (c_sz**2) * k2
        K0[im, im] = (c_sz**2) * k2
        C1[ip, ip] = c_sz * omega_res * k_eff
        C1[im, im] = -c_sz * omega_res * k_eff
        K0[ip, im] = 1j * (c_sz**2) * g_res * k_par
        K0[im, ip] = -1j * (c_sz**2) * g_res * k_par

        if include_toroidicity and (idx + 1 < num_m):
            m_next = m_modes[idx + 1]
            k_couple = 0.5 * eps * (c_sz**2) * (
                (n / R)**2 + abs(m * m_next) / (r**2) + 0.5 * (alpha_p / R_eff)**2
            )
            for h in (0, 1):
                K0[2 * idx + h, 2 * (idx + 1) + h] = k_couple
                K0[2 * (idx + 1) + h, 2 * idx + h] = k_couple

    companion = np.block([
        [C1, K0],
        [np.eye(dim, dtype=np.complex128), np.zeros((dim, dim), dtype=np.complex128)],
    ])
    return companion, m_modes, alpha_p


def reconstruct_E_intensity(
    c_vec: np.ndarray,
    omega_val: float,
    m_modes: np.ndarray,
    r_grid: np.ndarray,
    theta_grid: np.ndarray,
    r_max: float,
    R_maj: float,
    alpha_0: float,
) -> np.ndarray:
    """
    Reconstructs normalized |E(r, theta)|^2 on the 2D poloidal cross-section
    from the helical Beltrami eigenvector components c_vec.
    """
    E_r = np.zeros_like(r_grid, dtype=np.complex128)
    E_theta = np.zeros_like(r_grid, dtype=np.complex128)
    E_phi = np.zeros_like(r_grid, dtype=np.complex128)

    # Toroidal metric Jacobian weighting: sqrt(R / h_phi)
    h_phi = R_maj + r_grid * np.cos(theta_grid)
    metric_weight = np.sqrt(R_maj / h_phi)
    k_r = alpha_0 / r_max

    for idx, m in enumerate(m_modes):
        c_p = c_vec[2 * idx]
        c_m = c_vec[2 * idx + 1]
        if abs(c_p) + abs(c_m) < 1e-5:
            continue

        if m == 0:
            rad_env = j0(k_r * r_grid)
            drad_env = -k_r * j1(k_r * r_grid)
        else:
            rad_env = j1(k_r * r_grid)
            drad_env = k_r * (
                j0(k_r * r_grid) - j1(k_r * r_grid) / np.maximum(k_r * r_grid, 1e-4)
            )

        phase = np.exp(1j * m * theta_grid) * metric_weight
        W_r = (1j * m / np.maximum(r_grid, 1e-3)) * rad_env * phase
        W_th = -drad_env * phase
        W_ph_p = 1j * (k_r * rad_env) * phase
        W_ph_m = -1j * (k_r * rad_env) * phase

        A_r = (c_p + c_m) * W_r
        A_th = (c_p + c_m) * W_th
        A_ph = c_p * W_ph_p + c_m * W_ph_m

        E_r += 1j * omega_val * A_r
        E_theta += 1j * omega_val * A_th
        E_phi += 1j * omega_val * A_ph

    E_sq = np.abs(E_r)**2 + np.abs(E_theta)**2 + np.abs(E_phi)**2
    return E_sq / np.max(E_sq)


if __name__ == "__main__":
    R_val, r_val, R_eff_val = 1.0, 0.30, 0.28
    m_max = 5
    dim = 2 * (2 * m_max + 1)
    n_grid = np.linspace(0.0, 10.0, 300)

    # 1. Locate avoided crossing between Branch 2 and Branch 3
    branches = np.zeros((len(n_grid), dim))
    for i, n in enumerate(n_grid):
        comp, _, _ = build_toroidal_companion(
            n=n, m_max=m_max, R=R_val, r=r_val, R_eff=R_eff_val
        )
        w_raw = eigvals(comp)
        pos_w = np.sort(np.real(w_raw[np.real(w_raw) > 1e-6]))
        branches[i, :] = pos_w[:dim]

    idx_cross = int(np.argmin(branches[:, 2] - branches[:, 1]))
    n_cross = n_grid[idx_cross]
    w_lower, w_upper = branches[idx_cross, 1], branches[idx_cross, 2]

    # 2. Extract eigenvectors at avoided crossing
    comp_cross, m_modes, alpha_p = build_toroidal_companion(
        n=n_cross, m_max=m_max, R=R_val, r=r_val, R_eff=R_eff_val
    )
    w_all, v_all = eig(comp_cross)
    pos_mask = np.real(w_all) > 1e-6
    w_pos = np.real(w_all[pos_mask])
    v_pos = v_all[dim:, pos_mask]
    order = np.argsort(w_pos)
    v_pos = v_pos[:, order]

    c_lower = v_pos[:, 1] / np.linalg.norm(v_pos[:, 1])
    c_upper = v_pos[:, 2] / np.linalg.norm(v_pos[:, 2])

    # 3. Reconstruct 2D poloidal field intensity |E(r, theta)|^2
    r_vec = np.linspace(1e-4, r_val, 100)
    theta_vec = np.linspace(0.0, 2.0 * np.pi, 180)
    RR, TT = np.meshgrid(r_vec, theta_vec, indexing="ij")
    XX, ZZ = RR * np.cos(TT), RR * np.sin(TT)

    E2_lower = reconstruct_E_intensity(
        c_lower, w_lower, m_modes, RR, TT, r_val, R_val, alpha_p
    )
    E2_upper = reconstruct_E_intensity(
        c_upper, w_upper, m_modes, RR, TT, r_val, R_val, alpha_p
    )

    # 4. Sweep inverse aspect ratio epsilon = r/R
    eps_sweep = np.linspace(0.08, 0.45, 22)
    gap_widths = []
    n_sweep = np.linspace(0.0, 10.0, 240)

    for eps_val in eps_sweep:
        r_curr = eps_val * R_val
        diffs = []
        for n_val in n_sweep:
            comp_tmp, _, _ = build_toroidal_companion(
                n=n_val, m_max=m_max, R=R_val, r=r_curr, R_eff=R_eff_val
            )
            w_tmp = eigvals(comp_tmp)
            pos_tmp = np.sort(np.real(w_tmp[np.real(w_tmp) > 1e-6]))
            diffs.append(pos_tmp[2] - pos_tmp[1])
        gap_widths.append(np.min(diffs))

    # 5. Plot 3-panel summary
    fig = plt.figure(figsize=(15.5, 4.8), dpi=150)

    ax1 = fig.add_subplot(1, 3, 1)
    cf1 = ax1.contourf(XX / r_val, ZZ / r_val, E2_lower, levels=40, cmap="inferno")
    ax1.add_patch(plt.Circle((0, 0), 1.0, color="white", fill=False, lw=1.2, ls="--"))
    ax1.set_aspect("equal")
    ax1.set_title(
        f"Lower Gap Edge ($\\omega_- = {w_lower:.2f}$, $n={n_cross:.2f}$)\n"
        "Antisymmetric Poloidal Dipole ($m = \\pm 1$)",
        fontsize=10,
    )
    ax1.set_xlabel("Normalized Radial $X/r$ (Outboard $\\rightarrow +1$)", fontsize=9)
    ax1.set_ylabel("Normalized Vertical $Z/r$", fontsize=9)
    plt.colorbar(cf1, ax=ax1, fraction=0.046, pad=0.04, label="Normalized $|E(r,\\theta)|^2$")

    ax2 = fig.add_subplot(1, 3, 2)
    cf2 = ax2.contourf(XX / r_val, ZZ / r_val, E2_upper, levels=40, cmap="inferno")
    ax2.add_patch(plt.Circle((0, 0), 1.0, color="white", fill=False, lw=1.2, ls="--"))
    ax2.set_aspect("equal")
    ax2.set_title(
        f"Upper Gap Edge ($\\omega_+ = {w_upper:.2f}$, $n={n_cross:.2f}$)\n"
        "Symmetric Inboard Hybrid ($m=0 \\oplus m=\\pm 1$)",
        fontsize=10,
    )
    ax2.set_xlabel("Normalized Radial $X/r$ (Inboard $\\rightarrow -1$)", fontsize=9)
    ax2.set_ylabel("Normalized Vertical $Z/r$", fontsize=9)
    plt.colorbar(cf2, ax=ax2, fraction=0.046, pad=0.04, label="Normalized $|E(r,\\theta)|^2$")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(
        eps_sweep,
        gap_widths,
        "o-",
        color="#1f77b4",
        lw=2.2,
        markersize=5,
        label="Numerical QEP Gap $\\Delta\\omega_{\\mathrm{gap}}$",
    )
    slope_ref = gap_widths[6] / eps_sweep[6]
    ax3.plot(
        eps_sweep[:14],
        slope_ref * eps_sweep[:14],
        "--",
        color="#d62728",
        lw=1.4,
        label="Linear Perturbative Trend $\\propto \\epsilon$",
    )
    ax3.axvline(0.30, color="gray", ls=":", lw=1.2, label="Nominal Torus ($\\epsilon = 0.30$)")
    ax3.set_title("Toroidicity-Induced Bandgap Width vs. $\\epsilon = r/R$", fontsize=10)
    ax3.set_xlabel("Inverse Aspect Ratio $\\epsilon = r / R$", fontsize=9)
    ax3.set_ylabel("Bandgap Width $\\Delta\\omega_{\\mathrm{gap}} / (c_{\\Sigma Z} R^{-1})$", fontsize=9)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig("sigmaz_poloidal_bandgap_sweep.png", dpi=200)
    plt.show()