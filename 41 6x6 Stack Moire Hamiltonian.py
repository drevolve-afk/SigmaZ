import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_6layer_moire_bdg(Nx=64, Ny=64, theta_deg=1.08, w0=0.078, w1=0.098):
    """
    Constructs the 12-component Nambu-layer sparse BdG matrix
    for a 6-sheeted chiral Moiré superlattice.
    """
    N_sites = Nx * Ny
    N_layers = 6
    theta = np.radians(theta_deg)

    # 1. Vertical Envelope Boundary Conditions (Hard-Wall Dirichlet)
    m_indices = np.arange(1, N_layers + 1)
    chi = np.sqrt(2.0 / 7.0) * np.sin(m_indices * np.pi / 7.0)

    # 2. Grid & Moiré Reciprocal Vectors
    d_lattice = 1.0  # Normalized unit spacing
    L_M = d_lattice / (2.0 * np.sin(theta / 2.0))

    x = np.linspace(0, L_M, Nx, endpoint=False)
    y = np.linspace(0, L_M, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    b1 = (2 * np.pi / L_M) * np.array([1.0, 0.0])
    b2 = (2 * np.pi / L_M) * np.array([1 / 2, np.sqrt(3) / 2])

    # 3. Interlayer Tunneling Operators U_{m, m+1}
    def get_interlayer_U(layer_idx):
        # Phase shift per layer reflecting C6 chiral rotation
        phi = (layer_idx - 1) * (np.pi / 3.0)
        phase_factor = np.exp(1j * (b1[0] * X + b1[1] * Y + phi))
        # Effective Moiré tunneling amplitude
        U_grid = w0 + 2.0 * w1 * np.real(phase_factor)
        return sp.diags(U_grid.flatten())

    # 4. Assemble 6x6 Intra/Inter-layer Matrix T_inter
    T_blocks = [[None for _ in range(N_layers)] for _ in range(N_layers)]

    # Single-layer kinetic term approximation (2D Laplacian)
    dx = L_M / Nx
    lap1d = sp.diags([1, -2, 1], [-1, 0, 1], shape=(Nx, Nx)) / (dx ** 2)
    H_intra_single = -sp.kronsum(lap1d, lap1d)

    for m in range(N_layers):
        T_blocks[m][m] = H_intra_single
        if m < N_layers - 1:
            U_m = get_interlayer_U(m + 1)
            T_blocks[m][m + 1] = U_m
            T_blocks[m + 1][m] = U_m.conj().T

    T_inter = sp.bmat(T_blocks, format='csr')

    # 5. Build Pairing Matrix Delta_spiral with Vertical Envelope
    Delta_blocks = [[None for _ in range(N_layers)] for _ in range(N_layers)]
    for m in range(N_layers):
        # Pairing gap modulated by vertical envelope chi_m and spiral phase
        delta_m = chi[m] * 0.05 * np.exp(1j * theta)
        Delta_blocks[m][m] = sp.eye(N_sites) * delta_m

    Delta_matrix = sp.bmat(Delta_blocks, format='csr')

    # 6. Construct Full 12-Component BdG Hamiltonian Matrix
    H_BdG = sp.bmat([
        [T_inter, Delta_matrix],
        [Delta_matrix.conj().T, -T_inter.conj()]
    ], format='csr')

    return H_BdG


# Run test diagonalization for lowest 10 energy eigenvalues
if __name__ == "__main__":
    H_BdG = build_6layer_moire_bdg(Nx=32, Ny=32, theta_deg=1.08)
    # Solve for eigenvalues near chemical potential E ~ 0
    eigenvalues, _ = spla.eigsh(H_BdG, k=10, sigma=0.0, which='LM')
    print("Lowest-energy BdG quasiparticle eigenvalues (eV):")
    print(np.sort(np.abs(eigenvalues)))