import numpy as np
from scipy.linalg import eigvals
from scipy.special import jn_zeros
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
) -> np.ndarray:
    """
    Constructs the companion matrix for the block-tridiagonal toroidal
    modified-Maxwell eigenvalue problem at toroidal mode number `n`.
    """
    eps = (r / R) if include_toroidicity else 0.0
    m_modes = np.arange(-m_max, m_max + 1)
    num_m = len(m_modes)
    dim = 2 * num_m  # 2 chiral helicities (+, -) per poloidal harmonic m

    # Radial confinement root alpha_{0, p} from Bessel J_0 zeros (adaptive pinning well)
    alpha_p = jn_zeros(0, p_radial)[-1]

    K0 = np.zeros((dim, dim), dtype=np.complex128)  # Stiffness / metric curvature block
    C1 = np.zeros((dim, dim), dtype=np.complex128)  # Linear-in-omega chiral drift block

    for idx, m in enumerate(m_modes):
        # Effective parallel wavenumber with toroidal rotational transform iota_0
        k_par = (n / R) - iota_0 * (m / r)

        # Total squared wavenumber including curvature shift -1 / (4 R^2)
        curvature_shift = (1.0 / (4.0 * R**2)) if include_toroidicity else 0.0
        k2 = k_par**2 + (m / r)**2 + (alpha_p / R_eff)**2 - curvature_shift
        k_eff = np.sqrt(max(k2, 1e-10))

        i_plus = 2 * idx
        i_minus = 2 * idx + 1

        # Diagonal block M_{m,m}
        K0[i_plus, i_plus] = (c_sz**2) * k2
        K0[i_minus, i_minus] = (c_sz**2) * k2

        # Chiral splitting from temporal magnetic-resonance error drift (+/- Omega_res * k)
        C1[i_plus, i_plus] = c_sz * omega_res * k_eff
        C1[i_minus, i_minus] = -c_sz * omega_res * k_eff

        # Off-diagonal helicity mixing from spatial resonance gradient g_res
        K0[i_plus, i_minus] = 1j * (c_sz**2) * g_res * k_par
        K0[i_minus, i_plus] = -1j * (c_sz**2) * g_res * k_par

        # Off-diagonal poloidal sideband coupling M_{m, m±1} ~ O(epsilon)
        if include_toroidicity and (idx + 1 < num_m):
            m_next = m_modes[idx + 1]
            k_couple = 0.5 * eps * (c_sz**2) * (
                (n / R)**2 + abs(m * m_next) / (r**2) + 0.5 * (alpha_p / R_eff)**2
            )
            for helicity in (0, 1):
                K0[2 * idx + helicity, 2 * (idx + 1) + helicity] = k_couple
                K0[2 * (idx + 1) + helicity, 2 * idx + helicity] = k_couple

    # Companion linearization of (w^2 I - w C1 - K0) c = 0:
    # [ C1   K0 ] [ w c ] = w [ w c ]
    # [  I    0 ] [  c  ]     [  c  ]
    identity = np.eye(dim, dtype=np.complex128)
    zeros = np.zeros((dim, dim), dtype=np.complex128)
    return np.block([[C1, K0], [identity, zeros]])


def compute_dispersion(n_grid: np.ndarray, **kwargs) -> np.ndarray:
    """Sweeps over toroidal mode numbers `n_grid` and extracts positive eigenfrequencies."""
    m_max = kwargs.get("m_max", 5)
    dim = 2 * (2 * m_max + 1)
    branches = np.zeros((len(n_grid), dim))

    for i, n in enumerate(n_grid):
        comp = build_toroidal_companion(n=n, **kwargs)
        w_raw = eigvals(comp)
        # Filter physical positive-frequency branches (Re(w) > 0)
        pos_w = np.sort(np.real(w_raw[np.real(w_raw) > 1e-6]))
        branches[i, :] = pos_w[:dim]

    return branches


if __name__ == "__main__":
    n_values = np.linspace(0.0, 10.0, 250)

    params = dict(
        m_max=5,
        R=1.0,
        r=0.30,
        R_eff=0.28,
        p_radial=1,
        c_sz=1.0,
        iota_0=0.35,
        omega_res=0.45,
        g_res=0.15,
    )

    # 1. Full coupled toroidal dispersion (chiral splitting + toroidicity gaps)
    omega_coupled = compute_dispersion(n_values, include_toroidicity=True, **params)

    # 2. Uncoupled cylindrical limit (eps = 0, Omega_res = 0, g_res = 0) for reference
    uncoupled_params = {**params, "omega_res": 0.0, "g_res": 0.0}
    omega_uncoupled = compute_dispersion(
        n_values, include_toroidicity=False, **uncoupled_params
    )

    # 3. Plot the lowest 8 eigenmode branches
    fig, ax = plt.subplots(figsize=(10, 6), dpi=140)

    num_plot = 8
    for b in range(0, num_plot, 2):
        # Reference degenerate cylindrical branches
        ax.plot(
            n_values,
            omega_uncoupled[:, b],
            color="gray",
            linestyle="--",
            linewidth=1.0,
            alpha=0.55,
            label="Uncoupled Limit ($\\epsilon=0, \\Omega_{\\mathrm{res}}=0$)" if b == 0 else "",
        )

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, num_plot))
    for b in range(num_plot):
        ax.plot(
            n_values,
            omega_coupled[:, b],
            color=colors[b],
            linewidth=2.0,
            label=f"Coupled Branch {b + 1}",
        )

    ax.set_title(
        "Modified Maxwell Toroidal Eigenmode Dispersion ($\\Sigma Z$ Resonance-Error Splitting)",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Toroidal Winding Number $n$", fontsize=11)
    ax.set_ylabel("Normalized Eigenfrequency $\\omega / (c_{\\Sigma Z} R^{-1})$", fontsize=11)
    ax.set_xlim(n_values[0], n_values[-1])
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig("sigmaz_toroidal_dispersion.png", dpi=200)
    plt.show()