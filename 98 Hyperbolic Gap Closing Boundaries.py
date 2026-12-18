import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

# Pauli matrices and 2x2 identity
I2 = np.eye(2, dtype=np.complex128)
s_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
s_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
s_z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def bdg_hamiltonian(kx, ky, mu=1.5, t=1.0, M_z=0.8, delta_s=0.4, d_amp=0.6):
    r"""4x4 Nambu-Gor'kov BdG Hamiltonian in Altland-Zirnbauer symmetry class D."""
    xi = -2.0 * t * (np.cos(kx) + np.cos(ky)) - mu
    h_hf = xi * I2 + M_z * s_z

    d_x = d_amp * np.sin(kx)
    d_y = d_amp * np.sin(ky)
    delta = (delta_s * I2 + d_x * s_x + d_y * s_y) @ (1j * s_y)

    h_hole = -np.conj(xi * I2 + M_z * s_z)
    return np.block([
        [h_hf, delta],
        [delta.conj().T, h_hole]
    ])


def fhs_chern_and_gap(nk=21, **params):
    """
    Compute the Fukui-Hatsugai-Suzuki (FHS) Chern number C and the
    minimum bulk quasiparticle gap |E_min| over an nk x nk BZ grid.
    """
    k_vals = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    occ_states = np.zeros((nk, nk, 4, 2), dtype=np.complex128)
    min_gap = np.inf

    for ix, kx in enumerate(k_vals):
        for iy, ky in enumerate(k_vals):
            evals, evecs = np.linalg.eigh(bdg_hamiltonian(kx, ky, **params))
            min_gap = min(min_gap, np.min(np.abs(evals)))
            occ_states[ix, iy] = evecs[:, :2]

    def link_det(psi1, psi2):
        d = np.linalg.det(psi1.conj().T @ psi2)
        return d / np.abs(d) if np.abs(d) > 1e-12 else 1.0 + 0.0j

    total_flux = 0.0
    for ix in range(nk):
        ix_n = (ix + 1) % nk
        for iy in range(nk):
            iy_n = (iy + 1) % nk
            u00, u10 = occ_states[ix, iy], occ_states[ix_n, iy]
            u11, u01 = occ_states[ix_n, iy_n], occ_states[ix, iy_n]

            plaquette = (
                link_det(u00, u10)
                * link_det(u10, u11)
                * np.conj(link_det(u01, u11))
                * np.conj(link_det(u00, u01))
            )
            total_flux += np.angle(plaquette)

    chern = int(np.round(total_flux / (2.0 * np.pi)))
    return chern, min_gap


def sweep_phase_diagram(mu_vals, Mz_vals, nk=19, t=1.0, delta_s=0.4, d_amp=0.6):
    """Sweep over (mu, M_z) grid and record Chern number C and bulk gap."""
    C_grid = np.zeros((len(Mz_vals), len(mu_vals)), dtype=int)
    gap_grid = np.zeros((len(Mz_vals), len(mu_vals)), dtype=float)

    for i_m, M_z in enumerate(Mz_vals):
        for i_mu, mu in enumerate(mu_vals):
            C, min_gap = fhs_chern_and_gap(
                nk=nk, mu=mu, t=t, M_z=M_z, delta_s=delta_s, d_amp=d_amp
            )
            C_grid[i_m, i_mu] = C
            gap_grid[i_m, i_mu] = min_gap

    return C_grid, gap_grid


def plot_phase_diagram(mu_vals, Mz_vals, C_grid, gap_grid, t=1.0, delta_s=0.4):
    """
    Plot the 2D topological phase diagram (C) and bulk gap (|E_min|)
    with exact hyperbolic PHIM gap-closing boundaries:
        M_z = sqrt((mu - shift)^2 + delta_s^2),  shift in {-4t, 0, +4t}
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    extent = [mu_vals[0], mu_vals[-1], Mz_vals[0], Mz_vals[-1]]

    # --- Panel 1: Discrete Chern Number C ---
    c_min, c_max = int(np.min(C_grid)), int(np.max(C_grid))
    levels = np.arange(c_min - 0.5, c_max + 1.5, 1.0)
    cmap_c = plt.get_cmap("RdBu_r", max(1, c_max - c_min + 1))
    norm_c = BoundaryNorm(levels, cmap_c.N)

    im1 = ax1.imshow(
        C_grid, origin="lower", extent=extent, aspect="auto",
        cmap=cmap_c, norm=norm_c, interpolation="nearest"
    )
    cbar1 = fig.colorbar(im1, ax=ax1, ticks=np.arange(c_min, c_max + 1))
    cbar1.set_label(r"Chern Number $C$", fontsize=11)

    # --- Panel 2: Minimum Bulk Quasiparticle Gap |E_min| ---
    im2 = ax2.imshow(
        gap_grid, origin="lower", extent=extent, aspect="auto",
        cmap="viridis", interpolation="bilinear"
    )
    cbar2 = fig.colorbar(im2, ax=ax2)
    cbar2.set_label(r"Min Bulk Gap $|E_{\min}| / t$", fontsize=11)

    # Overlay exact hyperbolic PHIM gap-closing boundaries on both panels
    mu_line = np.linspace(mu_vals[0], mu_vals[-1], 500)
    shifts = [
        (-4.0 * t, r"$\Gamma = (0,0)$"),
        (0.0,      r"$\Gamma = (\pi,0),(0,\pi)$"),
        (4.0 * t,  r"$\Gamma = (\pi,\pi)$"),
    ]
    line_styles = ["--", "-.", ":"]

    for (shift, lbl), ls in zip(shifts, line_styles):
        mz_bound = np.sqrt((mu_line - shift) ** 2 + delta_s ** 2)
        ax1.plot(mu_line, mz_bound, color="black", linestyle=ls, lw=1.3, alpha=0.85, label=lbl)
        ax2.plot(mu_line, mz_bound, color="white", linestyle=ls, lw=1.1, alpha=0.8)

    # Mark the trivial-dome threshold |M_z| = |delta_s| when delta_s != 0
    if abs(delta_s) > 1e-12:
        ax1.axhline(abs(delta_s), color="black", lw=0.8, alpha=0.4)
        ax2.axhline(abs(delta_s), color="white", lw=0.8, alpha=0.4)

    for ax, title in [
        (ax1, rf"Class D Phase Diagram ($\Delta_s/t = {delta_s:.2f}$)"),
        (ax2, rf"Min Bulk Gap $|E_{{\min}}|$ ($\Delta_s/t = {delta_s:.2f}$)"),
    ]:
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(r"Chemical Potential $\mu / t$", fontsize=11)
        ax.set_ylabel(r"Exchange Field $M_z / t$", fontsize=11)
        ax.set_xlim(mu_vals[0], mu_vals[-1])
        ax.set_ylim(Mz_vals[0], Mz_vals[-1])

    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.85)
    plt.show()


if __name__ == "__main__":
    t_val = 1.0
    delta_s_val = 0.4  # Set to 0.0 to recover the linear V-shaped boundaries
    d_amp_val = 0.6

    mu_vals = np.linspace(-6.0, 6.0, 35)
    Mz_vals = np.linspace(0.0, 3.0, 25)

    print(f"Sweeping {len(mu_vals)} x {len(Mz_vals)} grid (delta_s={delta_s_val})...")
    C_grid, gap_grid = sweep_phase_diagram(
        mu_vals, Mz_vals, nk=19, t=t_val, delta_s=delta_s_val, d_amp=d_amp_val
    )
    print("Unique Chern numbers found:", np.unique(C_grid))

    plot_phase_diagram(mu_vals, Mz_vals, C_grid, gap_grid, t=t_val, delta_s=delta_s_val)