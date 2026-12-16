import numpy as np
from scipy.linalg import eigvals
from scipy.special import jn_zeros
import matplotlib.pyplot as plt

def build_toroidal_companion(
    n: float,
    m_max: int = 4,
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
    return companion

# 2D parameter sweep over epsilon and omega_res
eps_vals = np.linspace(0.06, 0.45, 28)
omega_res_vals = np.linspace(0.0, 0.90, 28)
n_grid = np.linspace(0.0, 10.0, 120)

gap_map = np.zeros((len(omega_res_vals), len(eps_vals)))

for i, om_res in enumerate(omega_res_vals):
    for j, eps in enumerate(eps_vals):
        r_curr = eps * 1.0
        diffs = []
        for n in n_grid:
            comp = build_toroidal_companion(
                n=n, m_max=4, R=1.0, r=r_curr, R_eff=0.28, omega_res=om_res
            )
            w_raw = eigvals(comp)
            pos_w = np.sort(np.real(w_raw[np.real(w_raw) > 1e-6]))
            diffs.append(pos_w[2] - pos_w[1])
        gap_map[i, j] = np.min(diffs)

print("Gap map min / max:", np.min(gap_map), np.max(gap_map))

# Generate 2D Heatmap + Phase Boundary Contours
EPS, OM = np.meshgrid(eps_vals, omega_res_vals)

fig, ax = plt.subplots(figsize=(8.8, 6.2), dpi=160)
pcm = ax.pcolormesh(EPS, OM, gap_map, shading="auto", cmap="magma")
cbar = plt.colorbar(pcm, ax=ax, pad=0.03)
cbar.set_label("Toroidicity-Induced Bandgap Width $\\Delta\\omega_{\\mathrm{gap}} / (c_{\\Sigma Z} R^{-1})$", fontsize=10)

# Overlay iso-gap contour lines to highlight bandgap opening/closing boundary
levels = [0.02, 0.08, 0.16, 0.25, 0.35]
cs = ax.contour(EPS, OM, gap_map, levels=levels, colors="cyan", linewidths=1.3, linestyles=["--", "-", "-", "-", "-"])
ax.clabel(cs, inline=True, fontsize=8.5, fmt="%.2f")

# Mark nominal operating point (eps=0.30, omega_res=0.45)
ax.plot(0.30, 0.45, marker="*", color="lime", markersize=13, markeredgecolor="black", label="Nominal $\\Sigma Z$ Operating Point ($\\epsilon=0.30, \\Omega_{\\mathrm{res}}=0.45$)")

# Annotate physical phase regimes
ax.text(0.11, 0.72, "Chiral-Dominated\nGap-Closed Phase\n($\\Delta\\omega_{\\mathrm{gap}} \\approx 0$)", color="white", fontsize=9.5, ha="center", weight="bold")
ax.text(0.38, 0.16, "Toroidicity-Locked\nOpen-Bandgap Phase", color="black", fontsize=9.5, ha="center", weight="bold")

ax.set_title("2D Topological Phase Diagram: Bandgap Width $\\Delta\\omega_{\\mathrm{gap}}(\\epsilon, \\Omega_{\\mathrm{res}})$", fontsize=12, pad=12)
ax.set_xlabel("Inverse Aspect Ratio $\\epsilon = r / R$", fontsize=11)
ax.set_ylabel("Chiral Magnetic-Resonance Drift $\\Omega_{\\mathrm{res}}$", fontsize=11)
ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor="black", labelcolor="white")

plt.tight_layout()
plt.savefig("sigmaz_2d_phase_diagram.png", dpi=200)
print("Saved sigmaz_2d_phase_diagram.png successfully.")