import matplotlib.pyplot as plt
import mpmath
import numpy as np

# Set precision to handle arbitrary-degree Legendre functions
mpmath.mp.dps = 25


def eval_toroidal_p(m, n, eta_array):
    v = mpmath.mpf(n) - 0.5
    vals = []
    for e in eta_array:
        x = mpmath.cosh(e)
        # mpmath.legenp(v, m, x) evaluates associated Legendre P_v^m(x)
        res = mpmath.legenp(v, m, x)

        # Exact asymptotic normalization factor: sqrt(sinh(eta)) * exp(-n*eta)
        norm_factor = mpmath.sqrt(mpmath.sinh(e)) * mpmath.exp(-n * e)

        # Extract the real part to handle complex return types ('mpc')
        real_val = mpmath.re(res * norm_factor)
        vals.append(float(real_val))
    return np.array(vals)


# Spatial domain centered around the pinning boundary eta_0
eta = np.linspace(0.1, 2.5, 300)
eta_0 = 1.25

mode_pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]

fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
axes = axes.flatten()

for idx, (m, n) in enumerate(mode_pairs):
    ax = axes[idx]

    # Evaluate exact normalized mode profile
    P_val = eval_toroidal_p(m, n, eta)

    ax.plot(
        eta,
        P_val,
        label=rf"Normalized $P_{{{n}-1/2}}^{{{m}}}(\cosh \eta)$",
        color="navy",
        lw=2,
    )

    # Pinning Well Boundary
    ax.axvline(
        x=eta_0,
        color="crimson",
        linestyle="--",
        alpha=0.8,
        label=rf"Pinning Boundary ($\eta_0={eta_0}$)",
    )

    ax.axvspan(
        eta_0,
        eta[-1],
        color="crimson",
        alpha=0.08,
        label=r"Inner Vortex Well ($\eta > \eta_0$)",
    )
    ax.axvspan(
        eta[0],
        eta_0,
        color="lightgray",
        alpha=0.15,
        label=r"Outer Continuum ($\eta < \eta_0$)",
    )

    ax.set_title(
        f"Mode (m={m}, n={n}) | Degree $v={n-0.5}$", fontsize=11, fontweight="bold"
    )
    ax.set_xlabel(r"Toroidal Radial Coordinate $\eta$", fontsize=10)
    ax.set_ylabel(r"Normalized Amplitude", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8)

plt.suptitle(
    r"Exact Toroidal Harmonic Modes $P_{n-1/2}^m(\cosh \eta)$ across the Pinning Boundary",
    fontsize=14,
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()