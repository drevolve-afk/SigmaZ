import numpy as np
import matplotlib.pyplot as plt


def sweep_u_charge_entanglement_thresholds(
        u_list: list = [0.5, 1.0, 1.5, 2.0],
        sigma_vac: float = 0.5
):
    """
    Sweeps base coupling g0 across multiple variable charge states u
    to demonstrate how charge u shifts the PPT separability threshold.
    """
    g0_grid = np.linspace(0.01, 2.0, 300)
    lambda_min_0 = -0.110  # Pure HFB negative eigenvalue

    plt.figure(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for idx, u in enumerate(u_list):
        lambda_min_vals = []

        for g0_base in g0_grid:
            # Effective pairing coupling scales directly with charge u
            g0_eff = u * g0_base

            # Substrate noise dilution weights
            w_hfb = (g0_eff ** 2) / (g0_eff ** 2 + sigma_vac ** 2)
            w_noise = (sigma_vac ** 2) / (g0_eff ** 2 + sigma_vac ** 2)

            # Minimum PPT eigenvalue
            lambda_min_g0 = w_hfb * lambda_min_0 + w_noise * (1.0 / 9.0)
            lambda_min_vals.append(lambda_min_g0)

        # Analytical critical base threshold for this u
        g0_crit = (sigma_vac / u) * np.sqrt(1.0 / (9.0 * np.abs(lambda_min_0)))

        plt.plot(g0_grid, lambda_min_vals, color=colors[idx], linewidth=2,
                 label=f'$u = {u:.1f}$ (Exoton +{u:.1f}g / Endoton -{u:.1f}g)')
        plt.axvline(g0_crit, color=colors[idx], linestyle='--', alpha=0.7,
                    label=f'$g_{{0,\\mathrm{{crit}}}}(u={u:.1f}) = {g0_crit:.3f}$')

    plt.axhline(0.0, color='black', linestyle=':', linewidth=1.5, label=r'PPT Separability Bound ($\lambda = 0$)')

    plt.title(r'PPT Entanglement Thresholds across Variable Magnetic Charge $u$', fontsize=12)
    plt.xlabel(r'Base Pairing Coupling Strength $g_0$', fontsize=11)
    plt.ylabel(r'Minimum PPT Eigenvalue $\lambda_{\mathrm{min}}$', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    sweep_u_charge_entanglement_thresholds()