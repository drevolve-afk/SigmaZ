This repository contains the official Python simulation codebase for the ΣZ Framework. It provides high-performance numerical routines for modeling sub-Planckian continuum dynamics, topological defect triads (exoton-isoton-endoton), and quantum magnetohydrodynamic (QMHD) field evolution.

Key Features:

Self-Consistent Field Loop: Adaptive Zernike polynomial spectral decomposition convolved through an Optical Transfer Function (OTF) loop (50).

Many-Body Vortices: Numerical propagation and imaginary-time relaxation for multi-vortex topological defect configurations (37, 38, 48).

QMHD Continuum Solver: Non-linear fluid dynamics incorporating chiral anomalies, asymmetric stress-energy tensors, and cross-helicity invariants (40-47).

Moiré Stacking: simulate six-sheeted Moiré stack geometries, generating dynamic superlattice interference patterns and computing the critical magic twist angle (θ≈1.08°) where substrate-mediated topological phase transitions occur (49, 51-52).

Topological Non-Local Transport: Analysis of how topological defect triads generate non-local phase switching through elastoresonant Witten induction (53-57).

Phase-Space Engine: Interactive Nambu-Zernike-Anderson phase space simulations and Hartree-Fock-Bogoliubov (HFB) Hamiltonian solvers (58, 59).

Z Bosons: (62, 63, 64).

Plaquette Modeling: (65, 66).

Polygonal Damping: (67, 67.1).

Full Wannier Basis Interpolation Engine: implementation of Wigner-Seitz degeneracy weights, exact first/second $\mathbf{k}$-derivatives, Berry curvature via Kubo summation, dense Brillouin-zone density of states (DOS) / anomalous Hall integration, and a Nelder-Mead / Newton Weyl-node finder—demonstrated on a synthetic 2-band Weyl semimetal benchmark sampled on a coarse $8 \times 8 \times 8$ ab initio grid (92).

Effective Mass Tensor/Wannier Interpolator: Adding eval_effective_mass_tensor to WannierInterpolator vectorizes the intraband curvature and interband $\mathbf{k}\cdot\mathbf{p}$ summation across arbitrary batches of $\mathbf{k}$-points and extracts the principal effective masses $m^*_i / m_e$ by diagonalizing the $3 \times 3$ inverse mass tensor (93).
