import numpy as np

# Pauli matrices and 2x2 / 4x4 identities
I2 = np.eye(2, dtype=np.complex128)
s_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
s_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
s_z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

# Unitary transformation U from Nambu basis to Majorana basis: U C U^\dagger = K
U_maj = (1.0 / np.sqrt(2.0)) * np.block([
    [I2, I2],
    [-1j * I2, 1j * I2]
])


def bdg_hamiltonian(kx, ky, mu=1.5, t=1.0, M_z=0.8, delta_s=0.0, d_amp=0.6):
    """
    4x4 Nambu-Gor'kov BdG Hamiltonian in symmetry class D:
        h_HF(k) = xi(k) I_2 + M_eff . sigma
        Delta(k) = [delta_s I_2 + d(k) . sigma] (i s_y)
    Default parameters represent a chiral p-wave + Zeeman regime with C != 0.
    """
    # Tight-binding kinetic dispersion
    xi = -2.0 * t * (np.cos(kx) + np.cos(ky)) - mu

    # Effective exchange / magnetization field breaking time-reversal symmetry
    h_hf = xi * I2 + M_z * s_z

    # Odd-parity spin-triplet d-vector (e.g., from chiral Moire torsion gradient)
    # d_x + i d_y -> sin(kx) + i sin(ky)
    d_x = d_amp * np.sin(kx)
    d_y = d_amp * np.sin(ky)
    d_z = 0.0

    # Delta(k) = [delta_s I_2 + d(k) . sigma] (i s_y)
    # Ensures Delta(-k) = -Delta(k)^T (fermionic antisymmetry)
    delta = (delta_s * I2 + d_x * s_x + d_y * s_y + d_z * s_z) @ (1j * s_y)

    # Particle-hole partner block: -h_HF^*(-k)
    # For real xi(k) = xi(-k) and M_z s_z, -h_HF^*(-k) = -h_hf
    h_hole = -np.conj(xi * I2 + M_z * s_z)

    H = np.block([
        [h_hf, delta],
        [delta.conj().T, h_hole]
    ])
    return H


def verify_phs(kx=0.37, ky=-0.81, **params):
    """Check C H(k) C^{-1} = -H(-k) with C = (tau_x \otimes I_2) K."""
    tau_x_I2 = np.block([[np.zeros((2, 2)), I2], [I2, np.zeros((2, 2))]])
    H_k = bdg_hamiltonian(kx, ky, **params)
    H_mk = bdg_hamiltonian(-kx, -ky, **params)
    lhs = tau_x_I2 @ np.conj(H_k) @ tau_x_I2
    err = np.max(np.abs(lhs + H_mk))
    print(f"PHS verification error max|C H(k) C^-1 + H(-k)|: {err:.2e}")


def pfaffian_4x4(A):
    """
    Exact closed-form Pfaffian for a 4x4 skew-symmetric matrix A:
        Pf(A) = A[0,1]*A[2,3] - A[0,2]*A[1,3] + A[0,3]*A[1,2]
    """
    assert A.shape == (4, 4), "Expected a 4x4 matrix"
    return (
        A[0, 1] * A[2, 3]
        - A[0, 2] * A[1, 3]
        + A[0, 3] * A[1, 2]
    )


def compute_pfaffian_parity(**params):
    """
    Compute (-1)^C = prod_{Gamma in PHIM} sgn(Pf[i * H_tilde(Gamma)])
    over the 4 particle-hole invariant momenta in the 2D BZ.
    """
    phims = [(0.0, 0.0), (np.pi, 0.0), (0.0, np.pi), (np.pi, np.pi)]
    parity = 1
    details = {}

    for gx, gy in phims:
        H_g = bdg_hamiltonian(gx, gy, **params)
        H_tilde = U_maj @ H_g @ U_maj.conj().T
        # i * H_tilde(Gamma) is purely real and skew-symmetric
        M = np.real(1j * H_tilde)
        skew_err = np.max(np.abs(M + M.T))
        if skew_err > 1e-10:
            raise ValueError(f"Matrix not skew-symmetric at ({gx}, {gy}): {skew_err}")

        pf_val = pfaffian_4x4(M)
        sgn = int(np.sign(pf_val))
        parity *= sgn
        details[(round(gx / np.pi, 2), round(gy / np.pi, 2))] = (pf_val, sgn)

    return parity, details


def fhs_chern_number(nk=31, **params):
    """
    Fukui-Hatsugai-Suzuki (FHS) discretized Brillouin zone method
    for the non-Abelian Berry curvature of the occupied (E < 0) bands.
    """
    k_vals = np.linspace(-np.pi, np.pi, nk, endpoint=False)

    # Store occupied eigenstates (2 lowest bands for 4x4 BdG) on the grid
    occ_states = np.zeros((nk, nk, 4, 2), dtype=np.complex128)
    min_gap = np.inf

    for ix, kx in enumerate(k_vals):
        for iy, ky in enumerate(k_vals):
            evals, evecs = np.linalg.eigh(bdg_hamiltonian(kx, ky, **params))
            # Track minimum bulk quasiparticle gap around E = 0
            min_gap = min(min_gap, np.min(np.abs(evals)))
            # eigh returns sorted eigenvalues: indices 0, 1 are E < 0
            occ_states[ix, iy] = evecs[:, :2]

    # Compute U(1) link variables U_mu(k) = det(<u(k)|u(k+mu)>) / |det(...)|
    def link_det(psi1, psi2):
        overlap = psi1.conj().T @ psi2  # 2x2 matrix
        d = np.linalg.det(overlap)
        return d / np.abs(d)

    total_flux = 0.0
    for ix in range(nk):
        ix_next = (ix + 1) % nk
        for iy in range(nk):
            iy_next = (iy + 1) % nk

            u00 = occ_states[ix, iy]
            u10 = occ_states[ix_next, iy]
            u11 = occ_states[ix_next, iy_next]
            u01 = occ_states[ix, iy_next]

            Ux_00 = link_det(u00, u10)
            Uy_10 = link_det(u10, u11)
            Ux_01 = link_det(u01, u11)
            Uy_00 = link_det(u00, u01)

            # Lattice field strength F_xy in (-pi, pi]
            plaquette = Ux_00 * Uy_10 * np.conj(Ux_01) * np.conj(Uy_00)
            total_flux += np.angle(plaquette)

    chern = total_flux / (2.0 * np.pi)
    return int(np.round(chern)), chern, min_gap


if __name__ == "__main__":
    # Example parameter set (try varying mu: e.g. mu = 0.0, 2.0, 4.5, -2.0)
    params = dict(mu=1.5, t=1.0, M_z=0.8, delta_s=0.0, d_amp=0.6)

    print("=== Class D 4x4 Nambu-Gor'kov BdG Topological Invariants ===")
    verify_phs(**params)

    C_int, C_raw, min_gap = fhs_chern_number(nk=31, **params)
    parity, pf_details = compute_pfaffian_parity(**params)

    print(f"Minimum bulk gap |E_min|: {min_gap:.4f}")
    print(f"FHS Chern number C (raw): {C_raw:.6f} -> Rounded: {C_int}")
    print("Pfaffians at PHIMs (kx/pi, ky/pi):")
    for k_lbl, (pf_val, sgn) in pf_details.items():
        print(f"  Gamma={k_lbl}: Pf = {pf_val:+.4f}, sgn = {sgn:+d}")
    print(f"Pfaffian parity (-1)^C  : {parity:+d}")
    print(f"Consistency check ((-1)^{C_int} == {parity:+d}): {((-1) ** C_int) == parity}")