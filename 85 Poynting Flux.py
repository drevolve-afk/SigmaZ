import numpy as np
from scipy.linalg import eig
from scipy.special import j0, j1, jn_zeros
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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
):
    eps = r / R
    m_modes = np.arange(-m_max, m_max + 1)
    num_m = len(m_modes)
    dim = 2 * num_m
    alpha_p = jn_zeros(0, p_radial)[-1]

    K0 = np.zeros((dim, dim), dtype=np.complex128)
    C1 = np.zeros((dim, dim), dtype=np.complex128)

    for idx, m in enumerate(m_modes):
        k_par = (n / R) - iota_0 * (m / r)
        k2 = k_par**2 + (m / r)**2 + (alpha_p / R_eff)**2 - 1.0 / (4.0 * R**2)
        k_eff = np.sqrt(max(k2, 1e-10))

        ip, im = 2 * idx, 2 * idx + 1
        K0[ip, ip] = (c_sz**2) * k2
        K0[im, im] = (c_sz**2) * k2
        C1[ip, ip] = c_sz * omega_res * k_eff
        C1[im, im] = -c_sz * omega_res * k_eff
        K0[ip, im] = 1j * (c_sz**2) * g_res * k_par
        K0[im, ip] = -1j * (c_sz**2) * g_res * k_par

        if idx + 1 < num_m:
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

# Compute eigenvectors at the primary avoided crossing (n = 0.00, w_- = 7.2842, w_+ = 7.5246)
R_val, r_val, R_eff_val = 1.0, 0.30, 0.28
m_max = 5
dim = 2 * (2 * m_max + 1)

comp, m_modes, alpha_p = build_toroidal_companion(n=0.0, m_max=m_max, R=R_val, r=r_val, R_eff=R_eff_val)
w_all, v_all = eig(comp)
pos_mask = np.real(w_all) > 1e-6
w_pos = np.real(w_all[pos_mask])
v_pos = v_all[dim:, pos_mask]
order = np.argsort(w_pos)
w_pos = w_pos[order]
v_pos = v_pos[:, order]

w_lower, w_upper = w_pos[1], w_pos[2]
c_lower = v_pos[:, 1] / np.linalg.norm(v_pos[:, 1])
c_upper = v_pos[:, 2] / np.linalg.norm(v_pos[:, 2])

def compute_poynting_3d(c_vec, omega_val, r_pts, th_pts, ph_pts, n_mode=0.0, iota_0=0.35, g_res=0.15):
    """
    Reconstructs 3D Cartesian Poynting vector S = Re(E x H*) in toroidal coordinates:
      E = i * omega * A
      B = curl(A) = sum_m (lambda_m^(+) A_m^(+) + lambda_m^(-) A_m^(-))
      H_SigmaZ = B - (g_res / omega) grad(delta_Theta) x E
    """
    E_r = np.zeros_like(r_pts, dtype=np.complex128)
    E_th = np.zeros_like(r_pts, dtype=np.complex128)
    E_ph = np.zeros_like(r_pts, dtype=np.complex128)

    B_r = np.zeros_like(r_pts, dtype=np.complex128)
    B_th = np.zeros_like(r_pts, dtype=np.complex128)
    B_ph = np.zeros_like(r_pts, dtype=np.complex128)

    h_phi = R_val + r_pts * np.cos(th_pts)
    metric_weight = np.sqrt(R_val / h_phi)
    k_r = alpha_p / r_val

    for idx, m in enumerate(m_modes):
        c_p = c_vec[2 * idx]
        c_m = c_vec[2 * idx + 1]
        if abs(c_p) + abs(c_m) < 1e-5:
            continue

        if m == 0:
            rad_env = j0(k_r * r_pts)
            drad_env = -k_r * j1(k_r * r_pts)
        else:
            rad_env = j1(k_r * r_pts)
            drad_env = k_r * (j0(k_r * r_pts) - j1(k_r * r_pts) / np.maximum(k_r * r_pts, 1e-4))

        k_par = (n_mode / R_val) - iota_0 * (m / r_val)
        lam_m = np.sqrt(k_r**2 + (m / r_val)**2 + k_par**2)

        phase = np.exp(1j * (m * th_pts + n_mode * ph_pts)) * metric_weight
        W_r = (1j * m / np.maximum(r_pts, 1e-3)) * rad_env * phase
        W_th = -drad_env * phase
        W_ph_p = 1j * (k_r * rad_env) * phase
        W_ph_m = -1j * (k_r * rad_env) * phase

        A_r = (c_p + c_m) * W_r
        A_th = (c_p + c_m) * W_th
        A_ph = c_p * W_ph_p + c_m * W_ph_m

        E_r += 1j * omega_val * A_r
        E_th += 1j * omega_val * A_th
        E_ph += 1j * omega_val * A_ph

        # Beltrami curleigenproperty: curl(W^(+/-)) = +/- lam_m W^(+/-)
        B_r += lam_m * (c_p - c_m) * W_r
        B_th += lam_m * (c_p - c_m) * W_th
        B_ph += lam_m * (c_p * W_ph_p - c_m * W_ph_m)

    # Constitutive axion/resonance-error magnetic field H_SigmaZ = B + (g_res / omega) (e_phi x E)
    # Since e_phi x (E_r e_r + E_th e_th + E_ph e_ph) = E_r e_th - E_th e_r:
    H_r = B_r - (g_res / omega_val) * E_th
    H_th = B_th + (g_res / omega_val) * E_r
    H_ph = B_ph

    # Toroidal cross product S = Re(E x H*)
    S_r = np.real(E_th * np.conj(H_ph) - E_ph * np.conj(H_th))
    S_th = np.real(E_ph * np.conj(H_r) - E_r * np.conj(H_ph))
    S_ph = np.real(E_r * np.conj(H_th) - E_th * np.conj(H_r))

    # Convert (S_r, S_th, S_ph) to 3D Cartesian (Sx, Sy, Sz)
    # e_r  = (cos th cos ph, cos th sin ph, sin th)
    # e_th = (-sin th cos ph, -sin th sin ph, cos th)
    # e_ph = (-sin ph, cos ph, 0)
    Sx = S_r * np.cos(th_pts) * np.cos(ph_pts) - S_th * np.sin(th_pts) * np.cos(ph_pts) - S_ph * np.sin(ph_pts)
    Sy = S_r * np.cos(th_pts) * np.sin(ph_pts) - S_th * np.sin(th_pts) * np.sin(ph_pts) + S_ph * np.cos(ph_pts)
    Sz = S_r * np.sin(th_pts) + S_th * np.cos(th_pts)

    return Sx, Sy, Sz, S_r, S_th, S_ph

# Build 3D sampling grid inside the torus shell
r_samp = np.linspace(0.08 * r_val, 0.88 * r_val, 4)
th_samp = np.linspace(0, 2 * np.pi, 14, endpoint=False)
ph_samp = np.linspace(0, 2 * np.pi, 22, endpoint=False)
RR, TT, PP = np.meshgrid(r_samp, th_samp, ph_samp, indexing="ij")

X = (R_val + RR * np.cos(TT)) * np.cos(PP)
Y = (R_val + RR * np.cos(TT)) * np.sin(PP)
Z = RR * np.sin(TT)

Sx_l, Sy_l, Sz_l, Sr_l, Sth_l, Sph_l = compute_poynting_3d(c_lower, w_lower, RR, TT, PP)
Sx_u, Sy_u, Sz_u, Sr_u, Sth_u, Sph_u = compute_poynting_3d(c_upper, w_upper, RR, TT, PP)

S_mag_l = np.sqrt(Sx_l**2 + Sy_l**2 + Sz_l**2)
S_mag_u = np.sqrt(Sx_u**2 + Sy_u**2 + Sz_u**2)

print(f"Lower mode (w={w_lower:.3f}): mean |S_phi|={np.mean(np.abs(Sph_l)):.4f}, mean |S_theta|={np.mean(np.abs(Sth_l)):.4f}, helical pitch |S_th/S_ph|={np.mean(np.abs(Sth_l))/(np.mean(np.abs(Sph_l))+1e-9):.3f}")
print(f"Upper mode (w={w_upper:.3f}): mean |S_phi|={np.mean(np.abs(Sph_u)):.4f}, mean |S_theta|={np.mean(np.abs(Sth_u)):.4f}, helical pitch |S_th/S_ph|={np.mean(np.abs(Sth_u))/(np.mean(np.abs(Sph_u))+1e-9):.3f}")

# Create translucent outer torus wireframe mesh
u_surf = np.linspace(0, 2 * np.pi, 48)
v_surf = np.linspace(0, 2 * np.pi, 24)
UU, VV = np.meshgrid(u_surf, v_surf)
X_surf = (R_val + r_val * np.cos(VV)) * np.cos(UU)
Y_surf = (R_val + r_val * np.cos(VV)) * np.sin(UU)
Z_surf = r_val * np.sin(VV)

fig = plt.figure(figsize=(15.5, 6.8), dpi=150)

for panel_idx, (Sx, Sy, Sz, S_mag, title_str) in enumerate([
    (Sx_l, Sy_l, Sz_l, S_mag_l, f"Lower Gap Edge ($\\omega_- = {w_lower:.2f}$)\nTight-Pitch Chiral Poloidal-Toroidal Helix"),
    (Sx_u, Sy_u, Sz_u, S_mag_u, f"Upper Gap Edge ($\\omega_+ = {w_upper:.2f}$)\nInboard-Compressed Toroidal Flux Ribbon"),
]):
    ax = fig.add_subplot(1, 2, panel_idx + 1, projection="3d")
    ax.plot_wireframe(X_surf, Y_surf, Z_surf, color="gray", alpha=0.14, lw=0.6)

    # Filter top 45% strongest flux vectors for visual clarity
    thresh = np.percentile(S_mag, 55)
    mask = S_mag >= thresh

    S_norm = S_mag[mask] / np.max(S_mag)
    colors = plt.cm.plasma(S_norm)

    # Normalize arrow directions and scale length smoothly
    scale = 0.14
    Ux = (Sx[mask] / S_mag[mask]) * (0.4 + 0.6 * S_norm) * scale
    Uy = (Sy[mask] / S_mag[mask]) * (0.4 + 0.6 * S_norm) * scale
    Uz = (Sz[mask] / S_mag[mask]) * (0.4 + 0.6 * S_norm) * scale

    q = ax.quiver(
        X[mask], Y[mask], Z[mask],
        Ux, Uy, Uz,
        colors=colors,
        linewidth=1.15,
        arrow_length_ratio=0.35,
    )

    mappable = plt.cm.ScalarMappable(cmap="plasma")
    mappable.set_array(S_norm)
    cbar = plt.colorbar(mappable, ax=ax, shrink=0.68, pad=0.06)
    cbar.set_label("Normalized Poynting Flux $|\\mathbf{S}| / |\\mathbf{S}|_{\\max}$", fontsize=9)

    ax.set_title(title_str, fontsize=11, pad=10)
    ax.set_xlabel("$X / R$", fontsize=9.5, labelpad=6)
    ax.set_ylabel("$Y / R$", fontsize=9.5, labelpad=6)
    ax.set_zlabel("$Z / R$", fontsize=9.5, labelpad=4)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_zlim(-0.45, 0.45)
    ax.view_init(elev=32, azim=-55)

plt.tight_layout()
plt.savefig("sigmaz_3d_helical_poynting.png", dpi=200)
print("Saved sigmaz_3d_helical_poynting.png successfully.")