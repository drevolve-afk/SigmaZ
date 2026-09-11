import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


def build_6layer_moire_bdg_sz(
        Nx=32,
        Ny=32,
        theta_deg=1.08,
        w0=0.078,
        w1=0.098,
        g_floor=103.0,
        g_thresh=585.725,
        Q=1,
        r_core_ratio=0.4641,
):
    r"""
    Constructs the 12-component Nambu-layer sparse BdG matrix for the 6-sheeted
    \Sigma Z chiral Moiré superlattice incorporating non-local Zernike filtering,
    scale-dependent magnetic charge screening, and Q=1 topological phase winding.
    """
    N_sites = Nx * Ny
    N_layers = 6
    theta = np.radians(theta_deg)

    # 1. Vertical Envelope Boundary Conditions (Hard-Wall Dirichlet)
    m_indices = np.arange(1, N_layers + 1)
    chi = np.sqrt(2.0 / 7.0) * np.sin(m_indices * np.pi / 7.0)

    # 2. Grid & Moiré Supercell Spatial Coordinates
    d_lattice = 1.0  # Normalized unit spacing
    L_M = d_lattice / (2.0 * np.sin(theta / 2.0))

    x = np.linspace(0, L_M, Nx, endpoint=False)
    y = np.linspace(0, L_M, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    # Reciprocal lattice vectors
    b1 = (2 * np.pi / L_M) * np.array([1.0, 0.0])

    # 3. Soliton Core Coordinates and Topologically Wound Phase Field (Q = 1)
    x_c, y_c = L_M / 2.0, L_M / 2.0
    R = np.sqrt((X - x_c) ** 2 + (Y - y_c) ** 2)
    Phi = np.arctan2(Y - y_c, X - x_c)

    # Topological seed winding exp(i * Q * phi)
    topological_phase = np.exp(1j * Q * Phi)

    # 4. Scale-Dependent Running Magnetic Charge Profile g_eff(r)
    # Zernike radial Gaussian window acting as the OTF spatial filter
    k_cut = 1.0 / (L_M * r_core_ratio)
    r_norm = R / L_M
    phi_zernike = 1.0 - np.exp(-((r_norm * k_cut) ** 2))
    g_eff_r = np.sqrt(g_floor ** 2 + (g_thresh ** 2 - g_floor ** 2) * phi_zernike)

    # Convert asymptotic energy scale (585.725 GeV -> ~16.43 meV gap modulation factor)
    # Scale normalized to set the physical BdG minigap threshold
    delta_scale = 0.05 * (g_eff_r / g_thresh)

    # 5. Interlayer Tunneling Operators U_{m, m+1}
    def get_interlayer_U(layer_idx):
        phi_shift = (layer_idx - 1) * (np.pi / 3.0)
        phase_factor = np.exp(1j * (b1[0] * X + b1[1] * Y + phi_shift))
        U_grid = w0 + 2.0 * w1 * np.real(phase_factor)
        return sp.diags(U_grid.flatten(), dtype=complex)

    # 6. Assemble 6x6 Intra/Inter-layer Kinematic Matrix T_inter
    T_blocks = [[None for _ in range(N_layers)] for _ in range(N_layers)]

    dx = L_M / Nx
    lap1d = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(Nx, Nx), dtype=float) / (dx ** 2)
    H_intra_single = -sp.kronsum(lap1d, lap1d)

    for m in range(N_layers):
        T_blocks[m][m] = H_intra_single
        if m < N_layers - 1:
            U_m = get_interlayer_U(m + 1)
            T_blocks[m][m + 1] = U_m
            T_blocks[m + 1][m] = U_m.conj().T

    T_inter = sp.bmat(T_blocks, format='csr')

    # 7. Convolved Exoton-Endoton Pairing Matrix \Delta_spiral with Q=1 Winding
    Delta_blocks = [[None for _ in range(N_layers)] for _ in range(N_layers)]
    for m in range(N_layers):
        # Local pairing field modulated by vertical envelope chi_m, scale screening, and phase
        delta_m_grid = chi[m] * delta_scale * topological_phase
        Delta_blocks[m][m] = sp.diags(delta_m_grid.flatten(), dtype=complex)

    Delta_matrix = sp.bmat(Delta_blocks, format='csr')

    # 8. Construct Full 12-Component BdG Hamiltonian Matrix
    H_BdG = sp.bmat(
        [[T_inter, Delta_matrix], [Delta_matrix.conj().T, -T_inter.conj()]],
        format='csr',
    )

    return H_BdG, L_M


def plot_sz_wavefunction_densities(
        Nx=32, Ny=32, theta_deg=1.08, Q=1, r_core_ratio=0.4641
):
    r"""
    Solves the low-energy \Sigma Z BdG Hamiltonian and visualizes the spatial probability
    densities across the 6-layer stack under Q=1 topological phase winding.
    """
    H_BdG, L_M = build_6layer_moire_bdg_sz(
        Nx=Nx, Ny=Ny, theta_deg=theta_deg, Q=Q, r_core_ratio=r_core_ratio
    )

    # Solve for the lowest positive eigenvalue pair (Kramers/PH doublets)
    eigenvalues, eigenvectors = spla.eigsh(H_BdG, k=2, sigma=0.01643, which='LM')

    psi_minigap = eigenvectors[:, 0]
    E_min = eigenvalues[0]

    N_layers = 6

    # Reshape eigenvector into [2 (Nambu u, v), 6 (Layers), Nx, Ny]
    psi_reshaped = psi_minigap.reshape(2, N_layers, Nx, Ny)

    u_amplitudes = psi_reshaped[0]
    v_amplitudes = psi_reshaped[1]

    # Total Layer Probability Density |\Psi_m(r)|^2 = |u_m|^2 + |v_m|^2
    density_layers = np.abs(u_amplitudes) ** 2 + np.abs(v_amplitudes) ** 2

    # Plot spatial density maps across all 6 layers
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))

    # Formatted single clean MathText block for supertitle
    title_str = (
        r"$\Sigma\mathrm{Z}\text{ Spatial Wavefunction Densities } |\Psi_m(\mathbf{r})|^2$"
        f"\n"
        r"($E_{\mathrm{minigap}} \approx "
        f"{E_min * 1000:.2f}"
        r"\text{ meV},\ \theta = "
        f"{theta_deg}^\circ"
        r",\ Q = "
        f"{Q}"
        r",\ r_{\mathrm{core}}/d \approx "
        f"{r_core_ratio}$)"
    )
    fig.suptitle(title_str, fontsize=13)

    x = np.linspace(0, L_M, Nx)
    y = np.linspace(0, L_M, Ny)

    for m in range(N_layers):
        ax = axes[m // 3, m % 3]
        im = ax.pcolormesh(
            x, y, density_layers[m], cmap='inferno', shading='nearest'
        )
        ax.set_title(
            f"Layer {m + 1} ($z_{m + 1} = {m + 1} c_z$)\n"
            r"$\chi_{" + str(m + 1) + r"} \approx "
                                      f"{np.sqrt(2 / 7) * np.sin((m + 1) * np.pi / 7):.4f}$",
            fontsize=10,
        )
        ax.set_xlabel("x ($L_M$)")
        ax.set_ylabel("y ($L_M$)")
        ax.set_aspect('equal')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_sz_wavefunction_densities()