import numpy as np
from scipy.linalg import eig
from scipy.special import jn_zeros
import matplotlib.pyplot as plt


def solve_defect_modes(
    n_max: int = 10,
    m_max: int = 3,
    R: float = 1.0,
    r: float = 0.30,
    R_eff0: float = 0.28,
    delta_well: float = -0.09,
    sigma_phi: float = 0.45,
    p_radial: int = 1,
    c_sz: float = 1.0,
    iota_0: float = 0.35,
    omega_res: float = 0.45,
    g_res: float = 0.15,
):
    """
    Solves the coupled (n, m, sigma) companion eigenvalue problem when a
    Gaussian pinning-well defect centered at phi = pi breaks toroidal symmetry
    and scatters toroidal harmonics n <-> n'.
    """
    eps = r / R
    n_modes = np.arange(-n_max, n_max + 1)
    m_modes = np.arange(-m_max, m_max + 1)
    num_n = len(n_modes)
    num_m = len(m_modes)
    dim = 2 * num_n * num_m
    alpha_p = jn_zeros(0, p_radial)[-1]

    k_well0_sq = (alpha_p / R_eff0) ** 2
    V0 = 2.0 * delta_well * k_well0_sq

    # Azimuthal Gaussian defect profile centered at phi = pi
    phi_quad = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    profile = V0 * np.exp(-0.5 * ((phi_quad - np.pi) / sigma_phi) ** 2)

    # Precompute toroidal scattering matrix V_{n - n'}
    V_mat = np.zeros((num_n, num_n), dtype=np.complex128)
    for i1, n1 in enumerate(n_modes):
        for i2, n2 in enumerate(n_modes):
            dn = int(n1 - n2)
            V_mat[i1, i2] = (
                np.mean(profile * np.exp(-1j * dn * phi_quad))
                if delta_well != 0.0
                else 0.0j
            )

    K0 = np.zeros((dim, dim), dtype=np.complex128)
    C1 = np.zeros((dim, dim), dtype=np.complex128)

    def flat_idx(in_idx: int, im_idx: int, h: int) -> int:
        return 2 * (in_idx * num_m + im_idx) + h

    for in1, n in enumerate(n_modes):
        for im1, m in enumerate(m_modes):
            k_par = (n / R) - iota_0 * (m / r)
            k2 = k_par**2 + (m / r) ** 2 + k_well0_sq - 1.0 / (4.0 * R**2)
            k_eff = np.sqrt(max(k2, 1e-10))

            ip = flat_idx(in1, im1, 0)
            im = flat_idx(in1, im1, 1)

            # Diagonal host continuum terms
            K0[ip, ip] += (c_sz**2) * k2
            K0[im, im] += (c_sz**2) * k2
            C1[ip, ip] += c_sz * omega_res * k_eff
            C1[im, im] += -c_sz * omega_res * k_eff
            K0[ip, im] += 1j * (c_sz**2) * g_res * k_par
            K0[im, ip] += -1j * (c_sz**2) * g_res * k_par

            # Poloidal toroidicity coupling (m <-> m + 1)
            if im1 + 1 < num_m:
                m_next = m_modes[im1 + 1]
                k_couple = (
                    0.5
                    * eps
                    * (c_sz**2)
                    * ((n / R) ** 2 + abs(m * m_next) / (r**2) + 0.5 * k_well0_sq)
                )
                for h in (0, 1):
                    idx_a = flat_idx(in1, im1, h)
                    idx_b = flat_idx(in1, im1 + 1, h)
                    K0[idx_a, idx_b] += k_couple
                    K0[idx_b, idx_a] += k_couple

            # Toroidal defect scattering coupling (n <-> n')
            for in2 in range(num_n):
                v_nn = V_mat[in1, in2]
                if abs(v_nn) > 1e-12:
                    for h in (0, 1):
                        K0[flat_idx(in1, im1, h), flat_idx(in2, im1, h)] += (
                            c_sz**2
                        ) * v_nn

    companion = np.block([
        [C1, K0],
        [np.eye(dim, dtype=np.complex128), np.zeros((dim, dim), dtype=np.complex128)],
    ])
    w_all, v_all = eig(companion)
    pos_mask = np.real(w_all) > 1e-6
    w_pos = np.real(w_all[pos_mask])
    v_pos = v_all[dim:, pos_mask]
    order = np.argsort(w_pos)
    w_pos = w_pos[order]
    v_pos = v_pos[:, order]

    # Evaluate azimuthal localization and m = +/-1 weight for the lowest 36 modes
    phi_grid = np.linspace(0, 2 * np.pi, 360)
    m_pm1_weights = []
    defect_localization = []
    densities_phi = []

    for k in range(min(36, len(w_pos))):
        vec = v_pos[:, k] / np.linalg.norm(v_pos[:, k])
        tensor = vec.reshape((num_n, num_m, 2))
        w_m1 = np.sum(np.abs(tensor[:, m_max - 1, :]) ** 2) + np.sum(
            np.abs(tensor[:, m_max + 1, :]) ** 2
        )
        m_pm1_weights.append(w_m1)

        psi_phi = np.zeros((num_m, 2, len(phi_grid)), dtype=np.complex128)
        for in_i, n_val in enumerate(n_modes):
            psi_phi += (
                tensor[in_i, :, :, None] * np.exp(1j * n_val * phi_grid)[None, None, :]
            )
        dens_phi = np.sum(np.abs(psi_phi) ** 2, axis=(0, 1))
        densities_phi.append(dens_phi)

        core_mask = np.abs(phi_grid - np.pi) < 1.5 * sigma_phi
        loc_frac = np.sum(dens_phi[core_mask]) / np.sum(dens_phi)
        defect_localization.append(loc_frac)

    return (
        w_pos[:36],
        v_pos[:, :36],
        np.array(m_pm1_weights),
        np.array(defect_localization),
        np.array(densities_phi),
        n_modes,
        m_modes,
        phi_grid,
    )


if __name__ == "__main__":
    # 1. Sweep defect depth |delta_well| from 0.00 to 0.14
    deltas = np.linspace(0.0, -0.14, 15)
    all_w, all_loc, all_m1 = [], [], []
    for dw in deltas:
        wp, _, wm1, locf, _, _, _, _ = solve_defect_modes(
            n_max=9, m_max=3, delta_well=dw, sigma_phi=0.45
        )
        all_w.append(wp)
        all_loc.append(locf)
        all_m1.append(wm1)

    # 2. Extract detailed mode profiles at delta_well = -0.09
    w_nom, _, w_m1_nom, loc_nom, dens_nom, _, _, phi_grid = solve_defect_modes(
        n_max=10, m_max=3, delta_well=-0.09, sigma_phi=0.45
    )

    in_gap_idx = [i for i in range(len(w_nom)) if 7.285 < w_nom[i] < 7.524]
    idx_defect = max(in_gap_idx, key=lambda i: loc_nom[i])
    idx_extended = min(in_gap_idx, key=lambda i: loc_nom[i])

    # 3. Plot defect emergence and azimuthal trapping
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=150)

    ax1.axhspan(
        7.284, 7.525, color="#ff7f0e", alpha=0.15, label="Host Toroidicity Bandgap $[7.284, 7.525]$"
    )
    ax1.axhline(7.284, color="#d62728", ls="--", lw=1.1)
    ax1.axhline(7.525, color="#d62728", ls="--", lw=1.1)

    for d_idx, dw in enumerate(deltas):
        wp = all_w[d_idx]
        locf = all_loc[d_idx]
        wm1 = all_m1[d_idx]
        mask_h = wm1 > 0.45
        sc = ax1.scatter(
            np.full(np.sum(mask_h), abs(dw)),
            wp[mask_h],
            c=locf[mask_h],
            cmap="plasma",
            vmin=0.05,
            vmax=0.65,
            s=34,
            edgecolors="none",
            zorder=3,
        )

    cbar = plt.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label(
        "Defect Core Localization Fraction ($|\\phi - \\pi| < 1.5\\sigma_\\phi$)", fontsize=9
    )

    ax1.plot(
        0.09,
        w_nom[idx_defect],
        "o",
        markersize=10,
        markerfacecolor="none",
        markeredgecolor="lime",
        markeredgewidth=2.0,
        zorder=4,
        label=f"Pinned Defect Mode ($\\omega_d = {w_nom[idx_defect]:.3f}$)",
    )
    ax1.set_title(
        "Defect-State Emergence in the $\\Sigma Z$ Bandgap vs. Well Depth", fontsize=11, pad=10
    )
    ax1.set_xlabel("Pinning-Well Defect Depth $|\\delta R_{\\mathrm{eff}} / R_{\\mathrm{eff},0}|$", fontsize=10)
    ax1.set_ylabel("Normalized Eigenfrequency $\\omega / (c_{\\Sigma Z} R^{-1})$", fontsize=10)
    ax1.set_xlim(-0.005, 0.145)
    ax1.set_ylim(7.15, 7.68)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    dens_def_norm = dens_nom[idx_defect] / np.max(dens_nom[idx_defect])
    dens_ext_norm = dens_nom[idx_extended] / np.max(dens_nom[idx_defect])

    well_profile = np.exp(-0.5 * ((phi_grid - np.pi) / 0.45) ** 2)
    ax2.fill_between(
        phi_grid,
        0,
        well_profile,
        color="#ff7f0e",
        alpha=0.16,
        label="Pinning-Well Defect Profile $\\delta R_{\\mathrm{eff}}(\\phi)$",
    )
    ax2.plot(
        phi_grid,
        dens_def_norm,
        color="#1f77b4",
        lw=2.4,
        label=f"Trapped Defect Mode ($\\omega_d = {w_nom[idx_defect]:.3f}$)",
    )
    ax2.plot(
        phi_grid,
        dens_ext_norm,
        "--",
        color="#555555",
        lw=1.6,
        label=f"Extended Background Mode ($\\omega = {w_nom[idx_extended]:.3f}$)",
    )

    ax2.axvline(np.pi, color="black", ls=":", lw=1.1)
    ax2.set_title(
        "Azimuthal Confinement $|\\Psi(\\phi)|^2$ Around Pinning Defect ($\\phi = \\pi$)",
        fontsize=11,
        pad=10,
    )
    ax2.set_xlabel("Toroidal Angle $\\phi$ (radians)", fontsize=10)
    ax2.set_ylabel("Normalized Mode Energy Density $|\\Psi(\\phi)|^2$", fontsize=10)
    ax2.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax2.set_xticklabels(["$0$", "$\\pi/2$", "$\\pi$ (Defect)", "$3\\pi/2$", "$2\\pi$"])
    ax2.set_xlim(0, 2 * np.pi)
    ax2.set_ylim(0, 1.12)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig("sigmaz_pinning_defect_mode.png", dpi=200)
    plt.show()