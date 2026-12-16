import numpy as np
from scipy.linalg import eig
from scipy.special import jn_zeros
import matplotlib.pyplot as plt


def solve_double_well_tunneling(
    n_max: int = 10,
    m_max: int = 3,
    R: float = 1.0,
    r: float = 0.30,
    R_eff0: float = 0.28,
    delta_well: float = -0.09,
    sigma_phi: float = 0.42,
    sep_angle: float = np.pi,
    p_radial: int = 1,
    c_sz: float = 1.0,
    iota_0: float = 0.35,
    omega_res: float = 0.45,
    g_res: float = 0.15,
):
    """
    Solves the coupled (n, m, sigma) companion eigenvalue problem for two
    identical pinning-well defects separated by angular distance `sep_angle`,
    extracting the bonding/antibonding doublet and tunnel splitting.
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

    phi1 = np.pi - 0.5 * sep_angle
    phi2 = np.pi + 0.5 * sep_angle

    phi_quad = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    profile = V0 * (
        np.exp(-0.5 * ((phi_quad - phi1) / sigma_phi) ** 2)
        + np.exp(-0.5 * ((phi_quad - phi2) / sigma_phi) ** 2)
    )

    V_mat = np.zeros((num_n, num_n), dtype=np.complex128)
    for i1, n1 in enumerate(n_modes):
        for i2, n2 in enumerate(n_modes):
            dn = int(n1 - n2)
            V_mat[i1, i2] = np.mean(profile * np.exp(-1j * dn * phi_quad))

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

            K0[ip, ip] += (c_sz**2) * k2
            K0[im, im] += (c_sz**2) * k2
            C1[ip, ip] += c_sz * omega_res * k_eff
            C1[im, im] += -c_sz * omega_res * k_eff
            K0[ip, im] += 1j * (c_sz**2) * g_res * k_par
            K0[im, ip] += -1j * (c_sz**2) * g_res * k_par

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

    phi_grid = np.linspace(0, 2 * np.pi, 360)
    cand_indices = [i for i in range(min(40, len(w_pos))) if 7.285 < w_pos[i] < 7.524]

    scored = []
    for k in cand_indices:
        vec = v_pos[:, k] / np.linalg.norm(v_pos[:, k])
        tensor = vec.reshape((num_n, num_m, 2))
        w_m1 = np.sum(np.abs(tensor[:, m_max - 1, :]) ** 2) + np.sum(
            np.abs(tensor[:, m_max + 1, :]) ** 2
        )
        psi_phi = np.zeros((num_m, 2, len(phi_grid)), dtype=np.complex128)
        for in_i, n_val in enumerate(n_modes):
            psi_phi += (
                tensor[in_i, :, :, None] * np.exp(1j * n_val * phi_grid)[None, None, :]
            )
        dens_phi = np.sum(np.abs(psi_phi) ** 2, axis=(0, 1))
        core_mask = (np.abs(phi_grid - phi1) < 1.5 * sigma_phi) | (
            np.abs(phi_grid - phi2) < 1.5 * sigma_phi
        )
        loc_frac = np.sum(dens_phi[core_mask]) / np.sum(dens_phi)
        scored.append((loc_frac * w_m1, k, w_pos[k], loc_frac, dens_phi))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored, phi_grid


if __name__ == "__main__":
    # 1. Sweep angular separation Delta_phi from 1.2 rad to pi rad
    sep_angles = np.linspace(1.2, np.pi, 14)
    splitting_list = []

    for sep in sep_angles:
        sc_modes, _ = solve_double_well_tunneling(n_max=9, m_max=3, sep_angle=sep)
        top2 = sorted(sc_modes[:2], key=lambda x: x[2])
        splitting_list.append(abs(top2[1][2] - top2[0][2]))

    split_arr = np.array(splitting_list)

    # 2. Extract antipodal double-well doublet at Delta_phi = pi
    sc_antipodal, phi_grid = solve_double_well_tunneling(
        n_max=10, m_max=3, sep_angle=np.pi
    )
    top2_nom = sorted(sc_antipodal[:2], key=lambda x: x[2])
    w_s_nom, dens_s = top2_nom[0][2], top2_nom[0][4]
    w_a_nom, dens_a = top2_nom[1][2], top2_nom[1][4]
    dw_tunnel_nom = abs(w_a_nom - w_s_nom)

    # 3. Plot tunnel splitting scaling and antipodal doublet profiles
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=150)

    ax1.semilogy(
        sep_angles,
        split_arr,
        "o-",
        color="#1f77b4",
        lw=2.2,
        markersize=5.5,
        label="Numerical Double-Well Splitting $\\Delta\\omega_{\\mathrm{tunnel}}$",
    )
    L_decay = 0.97
    wkb_ref = split_arr[2] * np.exp(-(sep_angles - sep_angles[2]) / L_decay)
    ax1.semilogy(
        sep_angles,
        wkb_ref,
        "--",
        color="#d62728",
        lw=1.6,
        label=f"Evanescent Overlap $\\propto e^{{-R\\Delta\\phi / L_{{\\mathrm{{decay}}}}}}$ ($L_{{\\mathrm{{decay}}}}=0.97R$)",
    )
    ax1.axvline(
        np.pi, color="gray", ls=":", lw=1.2, label="Antipodal Wells ($\\Delta\\phi = \\pi$)"
    )
    ax1.set_title(
        "Double-Well Tunnel Splitting $\\Delta\\omega_{\\mathrm{tunnel}}$ vs. Defect Separation",
        fontsize=11,
        pad=10,
    )
    ax1.set_xlabel("Angular Separation $\\Delta\\phi = |\\phi_2 - \\phi_1|$ (radians)", fontsize=10)
    ax1.set_ylabel(
        "Tunnel Splitting $\\Delta\\omega_{\\mathrm{tunnel}} / (c_{\\Sigma Z} R^{-1})$ (log scale)",
        fontsize=10,
    )
    ax1.set_xticks([1.2, np.pi / 2, 2.2, 2.7, np.pi])
    ax1.set_xticklabels(["$1.2$", "$\\pi/2$", "$2.2$", "$2.7$", "$\\pi$"])
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    max_d = max(np.max(dens_s), np.max(dens_a))
    dens_s_norm = dens_s / max_d
    dens_a_norm = dens_a / max_d

    well_double = np.exp(-0.5 * ((phi_grid - np.pi / 2) / 0.42) ** 2) + np.exp(
        -0.5 * ((phi_grid - 3 * np.pi / 2) / 0.42) ** 2
    )
    ax2.fill_between(
        phi_grid,
        0,
        well_double,
        color="#ff7f0e",
        alpha=0.15,
        label="Twin Pinning Wells ($\\phi_1 = \\pi/2, \\phi_2 = 3\\pi/2$)",
    )
    ax2.plot(
        phi_grid,
        dens_s_norm,
        color="#1f77b4",
        lw=2.3,
        label=f"Bonding Doublet ($\\omega_- = {w_s_nom:.4f}$)",
    )
    ax2.plot(
        phi_grid,
        dens_a_norm,
        "--",
        color="#d62728",
        lw=2.0,
        label=f"Antibonding Doublet ($\\omega_+ = {w_a_nom:.4f}$)",
    )

    ax2.axvline(np.pi / 2, color="black", ls=":", lw=1.0)
    ax2.axvline(3 * np.pi / 2, color="black", ls=":", lw=1.0)
    ax2.set_title(
        f"Antipodal Doublet Densities ($\\Delta\\omega_{{\\mathrm{{tunnel}}}} = {dw_tunnel_nom:.4f}$)",
        fontsize=11,
        pad=10,
    )
    ax2.set_xlabel("Toroidal Angle $\\phi$ (radians)", fontsize=10)
    ax2.set_ylabel("Normalized Energy Density $|\\Psi(\\phi)|^2$", fontsize=10)
    ax2.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
    ax2.set_xticklabels(
        ["$0$", "$\\pi/2$ (Well 1)", "$\\pi$", "$3\\pi/2$ (Well 2)", "$2\\pi$"]
    )
    ax2.set_xlim(0, 2 * np.pi)
    ax2.set_ylim(0, 1.15)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig("sigmaz_double_well_tunneling.png", dpi=200)
    plt.show()