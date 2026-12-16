import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def simulate_kerr_double_well(
    Lambda: float,
    dw_tunnel: float = 0.02798,
    t_max: float = 650.0,
    n_pts: int = 2000,
):
    """
    Integrates the coupled double-well Kerr equations for an initial packet
    100% localized in Well 1 (z(0) = 1) and returns time t and imbalance z(t).
    """
    J = 0.5 * dw_tunnel
    gamma = Lambda * dw_tunnel

    def rhs(t, y):
        psi1 = y[0] + 1j * y[1]
        psi2 = y[2] + 1j * y[3]
        dpsi1 = -1j * (-J * psi2 - gamma * (np.abs(psi1) ** 2) * psi1)
        dpsi2 = -1j * (-J * psi1 - gamma * (np.abs(psi2) ** 2) * psi2)
        return [dpsi1.real, dpsi1.imag, dpsi2.real, dpsi2.imag]

    y0 = [1.0, 0.0, 0.0, 0.0]  # Initial state: P_1(0) = 1, P_2(0) = 0
    t_eval = np.linspace(0.0, t_max, n_pts)
    sol = solve_ivp(rhs, (0.0, t_max), y0, t_eval=t_eval, rtol=1e-10, atol=1e-12)

    p1 = sol.y[0] ** 2 + sol.y[1] ** 2
    p2 = sol.y[2] ** 2 + sol.y[3] ** 2
    return sol.t, p1 - p2


if __name__ == "__main__":
    dw_tunnel = 0.02798

    # 1. Sweep Lambda across the self-trapping bifurcation (Lambda_c = 2.0)
    lambdas = np.linspace(0.0, 3.2, 65)
    mean_z = []
    min_z = []

    for lam in lambdas:
        _, z_arr = simulate_kerr_double_well(lam, dw_tunnel=dw_tunnel, t_max=1200.0, n_pts=4000)
        half = len(z_arr) // 2
        mean_z.append(np.mean(z_arr[half:]))
        min_z.append(np.min(z_arr[half:]))

    mean_z = np.array(mean_z)
    min_z = np.array(min_z)

    # 2. Plot time-domain trajectories and bifurcation order parameters
    regimes = [
        (0.0, "Linear Rabi Swap ($\\Lambda = 0.0$)", "#555555", "--"),
        (1.2, "Subcritical Josephson ($\\Lambda = 1.2$)", "#1f77b4", "-"),
        (1.96, "Near-Critical Slowing ($\\Lambda = 1.96$)", "#ff7f0e", "-"),
        (2.35, "Self-Trapped Locked ($\\Lambda = 2.35 > \\Lambda_c$)", "#d62728", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=150)

    for lam_val, lbl, col, ls in regimes:
        t_arr, z_arr = simulate_kerr_double_well(lam_val, dw_tunnel=dw_tunnel, t_max=550.0)
        ax1.plot(t_arr, z_arr, color=col, linestyle=ls, lw=2.0, label=lbl)

    ax1.axhline(0.0, color="black", ls=":", lw=1.0)
    ax1.set_title("Time-Domain Well Population Imbalance $z(t) = P_1(t) - P_2(t)$", fontsize=11, pad=10)
    ax1.set_xlabel("Normalized Time $t \\cdot (c_{\\Sigma Z} / R)$", fontsize=10)
    ax1.set_ylabel("Population Imbalance $z(t)$ ($+1$: Well 1, $-1$: Well 2)", fontsize=10)
    ax1.set_xlim(0, 550)
    ax1.set_ylim(-1.12, 1.15)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", fontsize=8.4, frameon=True)

    ax2.axvspan(
        2.0, 3.2, color="#d62728", alpha=0.12, label="Macroscopic Self-Trapping Phase ($\\Lambda > \\Lambda_c = 2$)"
    )
    ax2.plot(lambdas, mean_z, color="#d62728", lw=2.4, label="Time-Averaged Imbalance $\\langle z(t) \\rangle$")
    ax2.plot(lambdas, min_z, "--", color="#1f77b4", lw=1.8, label="Minimum Excursion $\\min_t z(t)$")
    ax2.axvline(
        2.0, color="black", ls="--", lw=1.3, label="Critical Threshold $\\Lambda_c = \\gamma I_0 / \\Delta\\omega_{\\mathrm{tunnel}} = 2$"
    )

    ax2.annotate(
        "Self-Trapping Bifurcation\n($\\gamma_{\\mathrm{crit}} I_0 = 2\\Delta\\omega_{\\mathrm{tunnel}} \\approx 0.0560$)",
        xy=(2.0, 0.50),
        xytext=(0.55, 0.68),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.92),
    )

    ax2.set_title("Self-Trapping Phase Transition vs. Nonlinearity $\\Lambda$", fontsize=11, pad=10)
    ax2.set_xlabel("Dimensionless Kerr Parameter $\\Lambda = \\gamma I_0 / \\Delta\\omega_{\\mathrm{tunnel}}$", fontsize=10)
    ax2.set_ylabel("Order Parameter ($\\langle z \\rangle$ and $\\min z$)", fontsize=10)
    ax2.set_xlim(0.0, 3.2)
    ax2.set_ylim(-1.08, 1.08)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True)

    plt.tight_layout()
    plt.savefig("sigmaz_kerr_self_trapping.png", dpi=200)
    plt.show()