import numpy as np
from scipy.linalg import eig
from scipy.special import jn_zeros
import matplotlib.pyplot as plt

def solve_defect_modes(
    n_max: int = 8,
    m_max: int = 3,
    R: float = 1.0,
    r: float = 0.30,
    R_eff0: float = 0.28,
    delta_well: float = -0.08,
    sigma_phi: float = 0.45,
    p_radial: int = 1,
    c_sz: float = 1.0,
    iota_0: float = 0.35,
    omega_res: float = 0.45,
    g_res: float = 0.15,
):
    eps = r / R
    n_modes = np.arange(-n_max, n_max + 1)
    m_modes = np.arange(-m_max, m_max + 1)
    num_n = len(n_modes)
    num_m = len(m_modes)
    dim = 2 * num_n * num_m
    alpha_p = jn_zeros(0, p_radial)[-1]

    k_well0_sq = (alpha_p / R_eff0)**2
    V0 = 2.0 * delta_well * k_well0_sq

    phi_quad = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    profile = V0 * np.exp(-0.5 * ((phi_quad - np.pi) / sigma_phi)**2)

    V_mat = np.zeros((num_n, num_n), dtype=np.complex128)
    for i1, n1 in enumerate(n_modes):
        for i2, n2 in enumerate(n_modes):
            dn = int(n1 - n2)
            V_mat[i1, i2] = np.mean(profile * np.exp(-1j * dn * phi_quad)) if delta_well != 0.0 else 0.0j

    K0 = np.zeros((dim, dim), dtype=np.complex128)
    C1 = np.zeros((dim, dim), dtype=np.complex128)

    def flat_idx(in_idx: int, im_idx: int, h: int) -> int:
        return 2 * (in_idx * num_m + im_idx) + h

    for in1, n in enumerate(n_modes):
        for im1, m in enumerate(m_modes):
            k_par = (n / R) - iota_0 * (m / r)
            k2 = k_par**2 + (m / r)**2 + k_well0_sq - 1.0 / (4.0 * R**2)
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
                k_couple = 0.5 * eps * (c_sz**2) * (
                    (n / R)**2 + abs(m * m_next) / (r**2) + 0.5 * k_well0_sq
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
                        K0[flat_idx(in1, im1, h), flat_idx(in2, im1, h)] += (c_sz**2) * v_nn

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

    # Measure m = +/- 1 weight and toroidal Inverse Participation Ratio (IPR) for each mode
    # IPR = sum_n (P_n)^2 / (sum_n P_n)^2; localized defect modes have low IPR across n (broad in n)
    phi_grid = np.linspace(0, 2 * np.pi, 360)
    m_pm1_weights = []
    defect_localization = []

    for k in range(min(30, len(w_pos))):
        vec = v_pos[:, k]
        vec /= np.linalg.norm(vec)
        # Reshape into (num_n, num_m, 2)
        tensor = vec.reshape((num_n, num_m, 2))
        # Weight in m = -1 and m = +1 (indices m_max - 1 and m_max + 1)
        w_m1 = np.sum(np.abs(tensor[:, m_max - 1, :])**2) + np.sum(np.abs(tensor[:, m_max + 1, :])**2)
        m_pm1_weights.append(w_m1)

        # Reconstruct azimuthal envelope |Psi(phi)|^2 summed over m, h
        psi_phi = np.zeros((num_m, 2, len(phi_grid)), dtype=np.complex128)
        for in_i, n_val in enumerate(n_modes):
            psi_phi += tensor[in_i, :, :, None] * np.exp(1j * n_val * phi_grid)[None, None, :]
        dens_phi = np.sum(np.abs(psi_phi)**2, axis=(0, 1))
        # Fraction of energy trapped within |phi - pi| < 1.5 * sigma_phi
        core_mask = np.abs(phi_grid - np.pi) < 1.5 * sigma_phi
        loc_frac = np.sum(dens_phi[core_mask]) / np.sum(dens_phi)
        defect_localization.append(loc_frac)

    return w_pos[:30], v_pos[:, :30], np.array(m_pm1_weights), np.array(defect_localization), n_modes, m_modes, phi_grid

# Sweep defect amplitude delta_well from 0.00 to -0.14
deltas = np.linspace(0.0, -0.14, 15)
sweep_freqs = []
sweep_locs = []
sweep_m1 = []

for dw in deltas:
    w_p, _, w_m1, loc_f, _, _, _ = solve_defect_modes(n_max=8, m_max=3, delta_well=dw, sigma_phi=0.45)
    sweep_freqs.append(w_p)
    sweep_locs.append(loc_f)
    sweep_m1.append(w_m1)

# Inspect at nominal defect delta_well = -0.09
w_nom, v_nom, w_m1_nom, loc_nom, n_modes, m_modes, phi_grid = solve_defect_modes(
    n_max=8, m_max=3, delta_well=-0.09, sigma_phi=0.45
)
# Find the most strongly localized m=+/-1 defect state inside [7.284, 7.525]
cand = [i for i in range(len(w_nom)) if 7.284 < w_nom[i] < 7.525 and w_m1_nom[i] > 0.45]
for i in cand:
    print(f"idx={i:2d}: w={w_nom[i]:.4f}, m=+/-1 weight={w_m1_nom[i]:.3f}, defect core loc={loc_nom[i]:.3f}")