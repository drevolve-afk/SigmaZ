import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm


def build_bdg_grid(k_vals, mu=1.5, t=1.0, M_z=0.8, delta_s=0.4, d_amp=0.6):
    r"""
    Construct the full (nk, nk, 4, 4) Nambu-Gor'kov BdG Hamiltonian array
    on a 2D Brillouin zone meshgrid.
    """
    nk = len(k_vals)
    KX, KY = np.meshgrid(k_vals, k_vals, indexing="ij")

    xi = -2.0 * t * (np.cos(KX) + np.cos(KY)) - mu
    dx = d_amp * np.sin(KX)
    dy = d_amp * np.sin(KY)

    # Pairing matrix entries: Delta = [delta_s I_2 + d(k) . sigma] (i sigma_y)
    #   Delta_00 = -dx + i dy
    #   Delta_01 =  delta_s
    #   Delta_10 = -delta_s
    #   Delta_11 =  dx + i dy
    d00 = -dx + 1j * dy
    d11 = dx + 1j * dy

    H = np.zeros((nk, nk, 4, 4), dtype=np.complex128)

    # Particle block: h_HF(k) = xi(k) I_2 + M_z sigma_z
    H[..., 0, 0] = xi + M_z
    H[..., 1, 1] = xi - M_z

    # Hole block: -h_HF^*(-k)
    H[..., 2, 2] = -(xi + M_z)
    H[..., 3, 3] = -(xi - M_z)

    # Upper-right pairing block: Delta(k)
    H[..., 0, 2] = d00
    H[..., 0, 3] = delta_s
    H[..., 1, 2] = -delta_s
    H[..., 1, 3] = d11

    # Lower-left pairing block: Delta^\dagger(k)
    H[..., 2, 0] = np.conj(d00)
    H[..., 3, 0] = delta_s
    H[..., 2, 1] = -delta_s
    H[..., 3, 1] = np.conj(d11)

    return H


def fhs_chern_and_gap(nk=31, **params):
    """
    Fully vectorized Fukui-Hatsugai-Suzuki (FHS) Chern number C and minimum
    bulk quasiparticle gap |E_min| using batched np.linalg.eigh on (nk, nk, 4, 4).
    """
    k_vals = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    H_grid = build_bdg_grid(k_vals, **params)

    # Batched Hermitian diagonalization over all (nk, nk) points at once
    # evals shape: (nk, nk, 4), evecs shape: (nk, nk, 4, 4)
    evals, evecs = np.linalg.eigh(H_grid)
    min_gap = float(np.min(np.abs(evals)))

    # Occupied negative-energy eigenstates (2 lowest bands): shape (nk, nk, 4, 2)
    occ = evecs[..., :2]

    # Periodic neighbor shifts along kx (axis 0) and ky (axis 1)
    occ_px = np.roll(occ, shift=-1, axis=0)  # u(kx + dk, ky)
    occ_py = np.roll(occ, shift=-1, axis=1)  # u(kx, ky + dk)

    # Batched 2x2 overlap matrices: <u(k) | u(k + mu)>
    ov_x = np.einsum("ijka,ijkb->ijab", occ.conj(), occ_px)
    ov_y = np.einsum("ijka,ijkb->ijab", occ.conj(), occ_py)

    # Gauge-invariant U(1) link variables from 2x2 determinants
    det_x = ov_x[..., 0, 0] * ov_x[..., 1, 1] - ov_x[..., 0, 1] * ov_x[..., 1, 0]
    det_y = ov_y[..., 0, 0] * ov_y[..., 1, 1] - ov_y[..., 0, 1] * ov_y[..., 1, 0]

    # Safe normalization against accidental zero overlap near gap closures
    Ux = np.where(np.abs(det_x) > 1e-12, det_x / np.abs(det_x), 1.0 + 0.0j)
    Uy = np.where(np.abs(det_y) > 1e-12, det_y / np.abs(det_y), 1.0 + 0.0j)

    # Plaquette product: Ux(i,j) * Uy(i+1,j) * conj(Ux(i,j+1)) * conj(Uy(i,j))
    plaquette = (
        Ux
        * np.roll(Uy, shift=-1, axis=0)
        * np.conj(np.roll(Ux, shift=-1, axis=1))
        * np.conj(Uy)
    )

    total_flux = np.sum(np.angle(plaquette))
    chern = int(np.round(total_flux / (2.0 * np.pi)))
    return chern, min_gap


def sweep_phase_diagram(mu_vals, Mz_vals, nk=25, t=1.0, delta_s=0.4, d_amp=0.6):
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
    """Plot the 2D topological phase diagram (C) and bulk gap (|E_min|)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    extent = [mu_vals[0], mu_vals[-1], Mz_vals[0], Mz_vals[-1]]

    # Panel 1: Discrete Chern Number C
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

    # Panel 2: Minimum Bulk Quasiparticle Gap |E_min|
    im2 = ax2.imshow(
        gap_grid, origin="lower", extent=extent, aspect="auto",
        cmap="viridis", interpolation="bilinear"
    )
    cbar2 = fig.colorbar(im2, ax=ax2)
    cbar2.set_label(r"Min Bulk Gap $|E_{\min}| / t$", fontsize=11)

    # Overlay exact hyperbolic PHIM gap-closing boundaries
    mu_line = np.linspace(mu_vals[0], mu_vals[-1], 500)
    shifts = [
        (-4.0 * t, r"$\Gamma = (0,0)$"),
        (0.0,      r"$\Gamma = (\pi,0),(0,\pi)$"),
        (4.0 * t,  r"$\Gamma = (\pi,\pi)$"),
    ]
    for (shift, lbl), ls in zip(shifts, ["--", "-.", ":"]):
        mz_bound = np.sqrt((mu_line - shift) ** 2 + delta_s ** 2)
        ax1.plot(mu_line, mz_bound, color="black", linestyle=ls, lw=1.3, alpha=0.85, label=lbl)
        ax2.plot(mu_line, mz_bound, color="white", linestyle=ls, lw=1.1, alpha=0.8)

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
    delta_s_val = 0.4
    d_amp_val = 0.6

    # High-resolution sweep
    mu_vals = np.linspace(-6.0, 6.0, 61)
    Mz_vals = np.linspace(0.0, 3.0, 41)

    t0 = time.perf_counter()
    C_grid, gap_grid = sweep_phase_diagram(
        mu_vals, Mz_vals, nk=25, t=t_val, delta_s=delta_s_val, d_amp=d_amp_val
    )
    elapsed = time.perf_counter() - t0

    print(f"Completed {len(mu_vals)}x{len(Mz_vals)} sweep (nk=25) in {elapsed:.2f} s")
    print("Unique Chern numbers found:", np.unique(C_grid))

    plot_phase_diagram(mu_vals, Mz_vals, C_grid, gap_grid, t=t_val, delta_s=delta_s_val)