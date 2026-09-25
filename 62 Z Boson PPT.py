import numpy as np
import matplotlib.pyplot as plt


def build_hfb_virtual_z_hamiltonian(
        k_val: float,
        r_val: float,
        m_Z: float = 91.187,
        m_H: float = 125.10,
        C_212_neg1: float = -0.71,
        C_222_neg2: float = 0.08,
        g0: float = 1.0,
        lambda_off: float = 0.0035  # fm
) -> np.ndarray:
    """Constructs the 6x6 Nambu-HFB Hamiltonian coupling Z and virtual Z*."""
    delta_E = m_H - 2 * m_Z  # ~ -57.27 GeV deficit
    hbar_c = 0.1973  # GeV * fm
    T_Z = (hbar_c * k_val) ** 2 / (2 * m_Z)

    # On-shell and off-shell single-particle channels
    h_Z = T_Z * np.eye(3)
    V_loc = 0.5 * m_Z * (r_val / lambda_off) ** 2
    h_Zstar = (T_Z + np.abs(delta_E) + V_loc) * np.eye(3)

    # Triad phase matrix and localized pairing field
    M_triad = np.array([
        [0.0, 0.0, C_222_neg2],
        [0.0, C_212_neg1, 0.0],
        [C_222_neg2, 0.0, 0.0]
    ], dtype=complex)

    f_env = np.exp(-r_val / lambda_off)
    Delta_phase = g0 * f_env * M_triad

    # Assemble Hamiltonian
    H_top = np.hstack([h_Z, Delta_phase])
    H_bot = np.hstack([Delta_phase.conj().T, -h_Zstar.conj()])
    return np.vstack([H_top, H_bot])


def compute_logarithmic_negativity(H_HFB: np.ndarray, tol: float = 1e-7) -> float:
    """Extracts state vector |psi>, performs partial transpose, and returns E_N."""
    evals, evecs = np.linalg.eigh(H_HFB)

    # Positive energy quasi-particle modes
    pos_mask = evals > 0
    U = evecs[:3, pos_mask]
    V = evecs[3:, pos_mask]

    kappa = np.conj(V) @ U.T
    psi = kappa.flatten()
    norm_psi = np.linalg.norm(psi)

    if norm_psi < tol:
        return 0.0

    psi = psi / norm_psi
    rho_9x9 = np.outer(psi, np.conj(psi))

    # Partial transposition with respect to subsystem Z*
    rho_4d = rho_9x9.reshape(3, 3, 3, 3)
    rho_PT_4d = np.transpose(rho_4d, (0, 3, 2, 1))
    rho_PT = rho_PT_4d.reshape(9, 9)

    # Calculate negative eigenvalues for PPT test
    pt_evals = np.linalg.eigvalsh(rho_PT)
    neg_evals = pt_evals[pt_evals < -tol]

    if len(neg_evals) > 0:
        return float(np.log2(1.0 + 2.0 * np.sum(np.abs(neg_evals))))
    return 0.0


# ==========================================
# 1D Spatial Sweep & Visualization
# ==========================================
if __name__ == "__main__":
    lambda_off = 0.0035  # fm (~ 3.5 x 10^-18 m)
    k_test = 1.2  # fm^-1

    # Grid spanning 0 to 4 times the decay radius
    r_grid = np.linspace(0.0, 4.0 * lambda_off, 200)
    E_N_values = []
    min_evals = []

    for r in r_grid:
        H_HFB = build_hfb_virtual_z_hamiltonian(k_val=k_test, r_val=r, lambda_off=lambda_off)
        E_N = compute_logarithmic_negativity(H_HFB)
        E_N_values.append(E_N)

    # Convert distance grid to units of lambda_off
    r_normalized = r_grid / lambda_off

    # Generate Plot
    plt.figure(figsize=(9, 5))
    plt.plot(r_normalized, E_N_values, color='#1f77b4', linewidth=2.5, label=r'Entanglement $E_N(r)$')
    plt.axvline(1.0, color='#d62728', linestyle='--', linewidth=1.5,
                label=r'Virtual Decay Horizon ($r = \lambda_{\mathrm{off}}$)')

    plt.title(r'Spatial Decay of Entanglement ($E_N$) in Virtual $Z^*$ Quasi-Particle', fontsize=12, pad=12)
    plt.xlabel(r'Normalized Distance ($r / \lambda_{\mathrm{off}}$)', fontsize=11)
    plt.ylabel(r'Logarithmic Negativity $E_N$ [ebits]', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, loc='upper right')
    plt.tight_layout()
    plt.show()