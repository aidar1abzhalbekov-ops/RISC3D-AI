"""Thin interface resistance between two z-layers (roadmap step 9 support).

A bond layer much thinner than the grid spacing (measured hybrid-bond pads are about
0.25 to 0.55 um, against dz = 10 um) cannot be resolved by voxels. It is represented
as a resistance per unit area R'' (m^2 K/W) in series with the z-face it sits on:

    G_face   = kz_face / dz                    (W/m^2K, the current face conductance)
    G_eff    = 1 / (1/G_face + R'')            (series with the interface)
    kz_eff   = G_eff * dz                      (replaces kz_face on that face)

The lateral conduction inside the thin layer (kxy * t) is neglected. It is
sheet-conductance k*t, which is small against the surrounding silicon (see the
validation test for the size of this error).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import linalg as sparse_linalg  # noqa: F401  (used by callers via solver)


def add_interface_resistance(solver, k_index: int, r_per_area: float) -> None:
    """Add a series resistance R'' (m^2 K/W) on the z-face between cells k and k+1.

    Modifies the solver in place and rebuilds its conduction operator and steady
    factorization caches, so the next solve uses the new interface.
    """
    if r_per_area < 0 or not np.isfinite(r_per_area):
        raise ValueError(f"r_per_area must be finite and >= 0, got {r_per_area}")
    nz = solver.shape[2]
    if not (0 <= k_index < nz - 1):
        raise ValueError(f"k_index must be in [0, {nz - 2}], got {k_index}")
    if r_per_area == 0.0:
        return
    dz = solver.bc.dz
    kface = solver._kz_face[:, :, k_index]
    g_face = kface / dz
    g_eff = 1.0 / (1.0 / g_face + r_per_area)
    solver._kz_face[:, :, k_index] = g_eff * dz
    solver._conduction_operator, solver._boundary_forcing = solver._build_conduction_operator()
    solver._steady_lu = None
    solver._steady_ilu = None
