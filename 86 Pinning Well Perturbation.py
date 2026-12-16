import numpy as np
from scipy.linalg import eig
from scipy.special import jn_zeros
import matplotlib.pyplot as plt

def build_defect_toroidal_companion(
    n_max: int = 8,
    m_max: int = 3,
    R: float = 1.0,
    r: float = 0.30,
    R_eff0: float = 0.28,
    delta_well: float = 0.08,   # Fractional depth of localized pinning-well defect dR_eff / R_eff0
    sigma_phi: float = 0.45,    # Toroidal angular width of defect (rad)
    p_radial: int = 1,
    c_sz: float = 1.0,
    iota_0: float = 0.35,
    omega_res: float = 0.45,
    g_res: float = 0.15,
):
    """
    Constructs the coupled (n, m, sigma) companion matrix when a localized
    toroidal defect perturbation delta_well * exp(-(phi - pi)^2 / (2 sigma_phi^2))
    modulates the adaptive pinning well radius R_eff(phi), breaking continuous
    toroidal translation invariance and coupling toroidal Bloch harmonics n <-> n'.
    """
    eps = r / R
    n_modes = np.arange(-n_max, n_max + 1)
    m_modes = np.arange(-m_max, m_max + 1)
    num_n = len(n_modes)
    num_m = len(m_modes)
    dim = 2 * num_n * num_m
    alpha_p = jn_zeros(0, p_radial)[-1]

    # Fourier components of defect potential V(phi) = -V_0 * exp(-(phi - pi)^2 / (2 sigma_phi^2))
    # Expanding (alpha_p / R_eff(phi))^2 approx k_well0^2 * (1 + 2 * delta_well * exp(...))
    # Fourier transform on [-pi, pi] centered at phi = pi:
    # V_{n - n'} = (1 / 2pi) int_0^{2pi} delta_V(phi) e^{-i (n - n') phi} dphi
    k_well0_sq = (alpha_p / R_eff0)**2
    V0 = 2.0 * delta_well * k_well0_sq

    def defect_fourier(dn: int) -> complex:
        if delta_well == 0.0:
            return 0.0j
        # Gaussian centered at phi = pi on [0, 2pi]
        phi_quad = np.linspace(0, 2 * np.pi, 512, endpoint=False)
        profile = V0 * np.exp(-0.5 * ((phi_quad - np.pi) / sigma_phi)**2)
        return np.mean(profile * np.exp(-1j * dn * phi_quad))

    # Precompute Fourier kernel V_mat[in1, in2]
    V_mat = np.zeros((num_n, num_n), dtype=np.complex128)
    for i1, n1 in enumerate(n_modes):
        for i2, n2 in enumerate(n_modes):
            V_mat[i1, i2] = defect_fourier(int(n1 - n2))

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

            # Unperturbed diagonal block
            K0[ip, ip] += (c_sz**2) * k2
            K0[im, im] += (c_sz**2) * k2
            C1[ip, ip] += c_sz * omega_res * k_eff
            C1[im, im] += -c_sz * omega_res * k_eff
            K0[ip, im] += 1j * (c_sz**2) * g_res * k_par
            K0[im, ip] += -1j * (c_sz**2) * g_res * k_par

            # Toroidicity m <-> m+1 coupling (diagonal in n)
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

            # Localized pinning-well defect scattering n <-> n' (diagonal in m, h)
            for in2 in range(num_n):
                v_nn = V_mat[in1, in2]
                if abs(v_nn) > 1e-12:
                    for h in (0, 1):
                        K0[flat_idx(in1, im1, h), flat_idx(in2, im1, h)] += (c_sz**2) * v_nn

    companion = np.block([
        [C1, K0],
        [np.eye(dim, dtype=np.complex128), np.zeros((dim, dim), dtype=np.complex128)],
    ])
    return companion, n_modes, m_modes

# Test defect depth sweep delta_well from 0 to 0.14 (negative = deeper attractive well, positive = barrier)
# Wait: attractive pinning-well deepening means R_eff increases locally -> (alpha_p / R_eff)^2 decreases!
# Let's check delta_well < 0 (attractive well deepening, V_0 < 0) so a bound state pulls down from the upper gap edge into [7.284, 7.525]!
deltas = np.linspace(0.0, -0.14, 15)
for d_w in [0.0, -0.04, -0.08, -0.12]:
    comp, n_modes, m_modes = build_defect_toroidal_companion(n_max=7, m_max=3, delta_well=d_w, sigma_phi=0.50)
    w_all = np.linalg.eigvals(comp)
    pos_w = np.sort(np.real(w_all[np.real(w_all) > 1e-6]))
    in_gap = pos_w[(pos_w > 7.284) & (pos_w < 7.525)]
    print(f"delta_well = {d_w:+.2f} -> modes in [7.284, 7.525]: {np.round(in_gap, 4)}")