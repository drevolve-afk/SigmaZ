import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.linalg import eigh
from scipy.special import eval_jacobi


# ---------------------------------------------------------
# 1. Zernike Polynomial Basis Generation
# ---------------------------------------------------------
def zernike_radial(n, m, r):
    """Computes radial Zernike polynomial R_n^m(r)"""
    if (n - m) % 2 != 0:
        return np.zeros_like(r)
    k = (n - m) // 2
    # Jacobi polynomial mapping for Zernike radial term
    P = eval_jacobi(k, 0, m, 2 * r ** 2 - 1)
    return (r ** m) * P


def generate_zernike_basis(N_max, grid_r, grid_theta):
    """Generates orthogonal Zernike modes up to degree N_max"""
    basis = []
    for n in range(N_max + 1):
        for m in range(-n, n + 1, 2):
            if abs(m) <= n and (n - abs(m)) % 2 == 0:
                R = zernike_radial(n, abs(m), grid_r)
                if m >= 0:
                    Z = R * np.cos(m * grid_theta)
                else:
                    Z = R * np.sin(abs(m) * grid_theta)
                # Mask outside unit disk
                Z[grid_r > 1.0] = 0.0
                basis.append(Z.flatten())
    return np.array(basis)


# ---------------------------------------------------------
# 2. Anderson-Pulay DIIS Convergence Accelerator
# ---------------------------------------------------------
class AndersonSolver:
    def __init__(self, memory_size=5):
        self.m = memory_size
        self.x_hist = []
        self.r_hist = []

    def compute_next(self, x_current, x_next):
        residual = x_next - x_current
        self.x_hist.append(x_current.copy())
        self.r_hist.append(residual.copy())

        if len(self.x_hist) > self.m:
            self.x_hist.pop(0)
            self.r_hist.pop(0)

        k = len(self.x_hist)
        if k == 1:
            return x_next

        # Form Gram matrix of residuals
        R = np.column_stack(self.r_hist)
        Gram = R.T @ R + 1e-8 * np.eye(k)

        # Solve constrained optimization via Lagrange multipliers
        A = np.block([[Gram, np.ones((k, 1))], [np.ones((1, k)), 0]])
        b = np.append(np.zeros(k), 1.0)

        try:
            weights = np.linalg.solve(A, b)[:k]
            x_opt = sum(w * x for w, x in zip(weights, self.x_hist))
            r_opt = sum(w * r for w, r in zip(weights, self.r_hist))
            return x_opt + 0.3 * r_opt
        except np.linalg.LinAlgError:
            return x_next


# ---------------------------------------------------------
# 3. HFB Hamiltonian Construction in Spinor Space
# ---------------------------------------------------------
def solve_hfb(alpha, eta, lambda_param, basis_matrix, grid_r):
    """
    Assembles and solves the 2x2 Nambu Spinor HFB system:
    [ h_single - mu     Delta     ] [ u ] = E [ u ]
    [   Delta*       -(h - mu)*   ] [ v ]   [ v ]
    """
    num_modes = basis_matrix.shape[0]

    # 1. Single-particle Hamiltonian block (Kinetic + Potential + Moiré)
    h_diag = np.diag([n ** 1.5 for n in range(1, num_modes + 1)])
    h_moiré = eta * np.random.randn(num_modes, num_modes) * 0.1
    h_single = h_diag + alpha * h_moiré

    # 2. Pairing gap matrix Δ (Anomalous density coupling)
    Delta = lambda_param * np.eye(num_modes)

    # 3. Construct 2x2 Nambu Matrix
    HFB_matrix = np.block([
        [h_single, Delta],
        [Delta.T, -h_single]
    ])

    # Diagonalize
    energies, eigenvectors = eigh(HFB_matrix)
    return energies, eigenvectors, HFB_matrix


# ---------------------------------------------------------
# 4. Interactive Visualization Setup
# ---------------------------------------------------------
fig, (ax_spectrum, ax_gap) = plt.subplots(1, 2, figsize=(13, 5))
plt.subplots_adjust(bottom=0.3)

# Grid setup (Polar to Cartesian)
r_vals = np.linspace(0, 1, 40)
theta_vals = np.linspace(0, 2 * np.pi, 40)
R_grid, Theta_grid = np.meshgrid(r_vals, theta_vals)
X = R_grid * np.cos(Theta_grid)
Y = R_grid * np.sin(Theta_grid)

# Precompute Zernike basis (N_max = 6 -> 28 basis modes)
basis = generate_zernike_basis(N_max=6, grid_r=R_grid, grid_theta=Theta_grid)
anderson = AndersonSolver(memory_size=4)

# Initial Params
params = {'alpha': 0.5, 'eta': 0.3, 'lambda': 0.4}

energies, vecs, _ = solve_hfb(params['alpha'], params['eta'], params['lambda'], basis, R_grid)

# Plot Eigenvalue Spectrum
bars = ax_spectrum.bar(range(len(energies)), energies, color=['blue' if e < 0 else 'red' for e in energies])
ax_spectrum.set_title("HFB Nambu-Gorkov Quasi-particle Energy Spectrum")
ax_spectrum.set_ylabel("Energy $E_n$")
ax_spectrum.axhline(0, color='black', lw=0.8, ls='--')

# Plot Spatial Order Parameter / Pairing Gap reconstructed from Zernike modes
u_state = vecs[:basis.shape[0], len(energies) // 2]  # Middle state
spatial_mode = sum(u_state[i] * basis[i].reshape(40, 40) for i in range(basis.shape[0]))

# Render mode using contourf and raw string title to avoid warnings
ax_gap.contourf(X, Y, spatial_mode, levels=30, cmap='magma')
ax_gap.set_title(r"Quasiparticle Wavefunction $\psi(\mathbf{r})$ (Zernike Mode)")
ax_gap.set_aspect('equal')

# Interactive Sliders
ax_alpha = plt.axes([0.15, 0.15, 0.65, 0.03])
ax_eta = plt.axes([0.15, 0.10, 0.65, 0.03])
ax_lam = plt.axes([0.15, 0.05, 0.65, 0.03])

s_alpha = Slider(ax_alpha, r'$\alpha$ (Field Strength)', 0.0, 2.0, valinit=params['alpha'])
s_eta = Slider(ax_eta, r'$\eta$ (Moiré Twist)', 0.0, 2.0, valinit=params['eta'])
s_lam = Slider(ax_lam, r'$\lambda$ (Pairing $\Delta$)', 0.0, 2.0, valinit=params['lambda'])


def update(val):
    a = s_alpha.val
    e = s_eta.val
    l = s_lam.val

    # Solve HFB
    E_new, V_new, HFB_mat = solve_hfb(a, e, l, basis, R_grid)

    # Apply Anderson Mixing on matrix diagonal for stability
    diag_mix = anderson.compute_next(np.diag(HFB_mat), np.diag(HFB_mat))

    # Update Spectrum
    for bar, h in zip(bars, E_new):
        bar.set_height(h)
        bar.set_color('blue' if h < 0 else 'red')

    # Update Zernike Reconstructed Wavefunction
    u_st = V_new[:basis.shape[0], len(E_new) // 2]
    sp_mode = sum(u_st[i] * basis[i].reshape(40, 40) for i in range(basis.shape[0]))

    # Clear and redraw contour smoothly
    ax_gap.clear()
    ax_gap.contourf(X, Y, sp_mode, levels=30, cmap='magma')
    ax_gap.set_title(r"Quasiparticle Wavefunction $\psi(\mathbf{r})$ (Zernike Mode)")
    ax_gap.set_aspect('equal')

    fig.canvas.draw_idle()


s_alpha.on_changed(update)
s_eta.on_changed(update)
s_lam.on_changed(update)

plt.show()