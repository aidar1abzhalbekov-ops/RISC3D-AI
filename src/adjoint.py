"""
Adjoint sensitivities for the steady-state thermal solve (roadmap step 5).

Formulation
-----------
The steady solve in ThermalSolver is  M @ T + f = 0  with  M = D^-1 A, where
D = diag(rho*cp) and A is the symmetric conduction matrix (harmonic-mean face
conductances plus the bottom boundary diagonal). Multiplying through by D
gives the symmetric system

    A @ T = -(q + c_b * T_amb),

where q is the volumetric source (W/m^3) and c_b is the bottom boundary
coefficient (c_b = h / dz on the bottom layer for Robin). Row-scaling by D
does not change the solution, so the adjoint is solved on A.

For a scalar output J(T) with gradient g = dJ/dT, the adjoint is

    A @ lam = g           (A is symmetric, so A^T = A)

and then, for each parameter theta,

    dJ/dtheta = lam^T @ (d(rhs)/dtheta - (dA/dtheta) @ T).

Two closed forms are used here:
    dJ/dq_i        = -lam_i                      (per W/m^3 of cell i)
    dJ/dc_b,i      = lam_i * (T_i - T_amb)       (bottom cells)
    dJ/dh          = sum_bottom lam_i * (T_i - T_amb) / dz

Output J is a log-sum-exp smooth maximum over all cells, which is
differentiable. Its value is reported with the true maximum and the bound
log(N)/beta on the difference.

Cost: one sparse factorization of A and one solve per output (the forward
solve factorizes M, so A is factorized once more here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse import linalg as sparse_linalg


@dataclass
class AdjointResult:
    smooth_peak_k: float          # log-sum-exp smooth maximum of T (K)
    true_peak_k: float            # exact max(T) (K)
    grad_q: np.ndarray            # dJ/dq, shape (nx, ny, nz), per W/m^3 of cell
    grad_h: Optional[float]       # dJ/dh (K per W/m^2K), None if not Robin
    lam: np.ndarray               # adjoint field, flat length N
    T: np.ndarray                 # steady temperature field, shape (nx, ny, nz), K


def build_symmetric_system(solver):
    """Return (A, rhs, bottom_coeff_full) for the solver's current state.

    A is the symmetric conduction matrix, CSC format. rhs = -(q + c_b*T_amb),
    flat. bottom_coeff_full has the bottom boundary coefficient in the z=0
    layer and zeros elsewhere, shape (nx, ny, nz).
    """
    nx, ny, nz = solver.shape
    N = nx * ny * nz
    rho_cp = solver._rho_cp.reshape(N)
    A = (sp.diags(rho_cp) @ solver._conduction_operator).tocsc()

    bottom = np.zeros((nx, ny, nz), dtype=np.float64)
    bottom[:, :, 0] = solver._bottom_boundary_coeff
    rhs = -(solver.q_map.reshape(N) + bottom.reshape(N) * solver.bc.t_ambient_k)
    return A, rhs, bottom


def lse_peak(T_flat: np.ndarray, beta: float):
    """Log-sum-exp smooth maximum and its gradient (softmax weights)."""
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    z = beta * T_flat
    m = z.max()
    e = np.exp(z - m)
    s = e.sum()
    value = (m + np.log(s)) / beta
    weights = e / s
    return float(value), weights


def adjoint_sensitivities(solver, beta: float = 2.0) -> AdjointResult:
    """Steady solve, then adjoint gradients of the smooth peak with respect to
    per-cell power density and (for Robin BC) the convective coefficient h.

    The solver's q_map is used as set. The steady field is computed with
    apply_result=False, so solver.T is not modified.
    """
    nx, ny, nz = solver.shape
    N = nx * ny * nz

    T3 = solver.solve_steady_state(apply_result=False)
    T_flat = T3.reshape(N)

    A, rhs, _ = build_symmetric_system(solver)

    # Sanity: the symmetric system must reproduce the forward solve.
    residual = np.linalg.norm(A @ T_flat - rhs) / max(np.linalg.norm(rhs), 1e-300)
    if residual > 1e-8:
        raise RuntimeError(f"symmetric system residual {residual:.3e} exceeds 1e-8")

    smooth, w = lse_peak(T_flat, beta)
    lam = sparse_linalg.spsolve(A, w)

    grad_q = (-lam).reshape(nx, ny, nz)

    grad_h = None
    if solver.bc.bottom_bc == "robin":
        T_amb = solver.bc.t_ambient_k
        Tb = T3[:, :, 0]
        lam_b = lam.reshape(nx, ny, nz)[:, :, 0]
        grad_h = float(np.sum(lam_b * (Tb - T_amb)) / solver.bc.dz)

    return AdjointResult(
        smooth_peak_k=smooth,
        true_peak_k=float(T3.max()),
        grad_q=grad_q,
        grad_h=grad_h,
        lam=lam,
        T=T3,
    )


# Every ranking produced here is on a single mesh. Roadmap step 1 (convergence)
# has not run, so no sensitivity is labelled converged.
MESH_STATUS = "unconverged: single mesh, convergence not established (roadmap step 1 pending)"


def block_power_sensitivities(optimizer, layout, beta: float = 2.0):
    """Rank the blocks of a fixed layout by dJ/dP (K per W of block power).

    Each block's power is spread uniformly over its footprint, in the same way
    as the optimizer's own planar or volumetric rule. The block sensitivity is
    the adjoint gradient summed over that footprint, divided by the cell count
    and cell volume, so it is the derivative with respect to total block power.

    Returns (ranking, adjoint_result), where ranking is sorted by |dJ/dP|
    descending and each entry carries mesh_status.
    """
    o = optimizer
    if o.overlap_voxels(layout) > 0:
        raise ValueError("layout overlaps; sensitivities are undefined for it")
    s = o.solver
    nx, ny, nz = s.shape
    vol = o.cell_volume

    q = np.zeros((nx, ny, nz), dtype=np.float64)
    spans = []
    for idx, blk in enumerate(o.catalog):
        x0, y0 = layout[idx]
        w, d = o.extents[idx]
        if o.power_placement == "volumetric":
            zs = slice(o.z_die_start, o.z_die_end)
        else:
            zs = slice(o.z_die_start, o.z_die_start + 1)
        sl = (slice(x0, x0 + w), slice(y0, y0 + d), zs)
        ncell = w * d * (zs.stop - zs.start)
        q[sl] += blk.power_w / (ncell * vol)
        spans.append((sl, ncell, blk))

    s.q_map[...] = q
    result = adjoint_sensitivities(s, beta=beta)

    ranking = []
    for sl, ncell, blk in spans:
        dJdP = float(result.grad_q[sl].sum() / (ncell * vol))
        ranking.append({
            "name": blk.name,
            "power_w": blk.power_w,
            "dJ_dP_K_per_W": dJdP,
            "mesh_status": MESH_STATUS,
        })
    ranking.sort(key=lambda e: abs(e["dJ_dP_K_per_W"]), reverse=True)
    return ranking, result
