"""Adjoint sensitivities for the steady solve (roadmap step 5).

Every gradient is checked against a central finite difference on the actual
solver, not against a second formula. The symmetric-system check guards the
claim that A = D*M is the operator the adjoint acts on.
"""
import dataclasses
import os

import numpy as np
import pytest

from src.adjoint import adjoint_sensitivities, build_symmetric_system
from src.config_loader import load_config
from src.optimizer import ChipletBlock, ChipletPlacementOptimizer

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "stage2_config.json")

SMALL_CATALOG = (
    ChipletBlock(name="BlockA", power_w=12.0, width_um=2000, depth_um=2000),
    ChipletBlock(name="BlockB", power_w=8.0, width_um=2000, depth_um=2000),
)


@pytest.fixture(scope="module")
def base():
    cfg = load_config(os.path.abspath(CFG_PATH))
    cfg = dataclasses.replace(cfg, grid=dataclasses.replace(cfg.grid, nx=16, ny=16))
    opt = ChipletPlacementOptimizer(cfg, catalog=SMALL_CATALOG, seed=0)
    s = opt.solver
    nx, ny, nz = s.shape
    zb = opt.z_die_start
    vol = s.bc.dx * s.bc.dy * s.bc.dz
    q = np.zeros((nx, ny, nz))
    q[2:6, 2:6, zb] = 12.0 / (16 * vol)
    q[9:13, 9:13, zb] = 8.0 / (16 * vol)
    s.q_map[...] = q
    return cfg, opt, q


class TestSymmetricSystem:
    def test_row_scaled_operator_is_symmetric(self, base):
        _, opt, _ = base
        A, _, _ = build_symmetric_system(opt.solver)
        asym = abs(A - A.T).max()
        scale = abs(A).max()
        assert asym / scale < 1e-12

    def test_unscaled_operator_is_not_symmetric(self, base):
        # Guards the premise: M = D^-1 A is not symmetric when rho*cp varies.
        _, opt, _ = base
        M = opt.solver._conduction_operator.tocsr()
        assert abs(M - M.T).max() / abs(M).max() > 1e-4

    def test_symmetric_system_reproduces_forward_solve(self, base):
        _, opt, _ = base
        s = opt.solver
        T = s.solve_steady_state(apply_result=False).reshape(-1)
        A, rhs, _ = build_symmetric_system(s)
        assert np.linalg.norm(A @ T - rhs) / np.linalg.norm(rhs) < 1e-8


class TestPowerGradient:
    @pytest.mark.parametrize("which", ["hottest", "mid-die", "cold-corner"])
    def test_matches_central_difference(self, base, which):
        _, opt, q = base
        s = opt.solver
        nx, ny, nz = s.shape
        s.q_map[...] = q
        r = adjoint_sensitivities(s, beta=2.0)
        if which == "hottest":
            cell = np.unravel_index(np.argmax(r.T), r.T.shape)
        elif which == "mid-die":
            cell = (4, 4, opt.z_die_start)
        else:
            cell = (0, 0, nz - 1)

        d = 1e6
        qp, qm = q.copy(), q.copy()
        qp[cell] += d
        qm[cell] -= d
        s.q_map[...] = qp
        Jp = adjoint_sensitivities(s, beta=2.0).smooth_peak_k
        s.q_map[...] = qm
        Jm = adjoint_sensitivities(s, beta=2.0).smooth_peak_k
        s.q_map[...] = q

        fd = (Jp - Jm) / (2 * d)
        adj = r.grad_q[cell]
        assert abs(adj - fd) / max(abs(fd), 1e-300) < 1e-5


class TestConvectionGradient:
    def test_h_gradient_matches_rebuilt_solver(self, base):
        cfg, opt, q = base
        h = cfg.boundary_conditions.h_convective
        eps = 1e-4
        vals = {}
        for hh in (h * (1 + eps), h * (1 - eps)):
            c2 = dataclasses.replace(
                cfg, boundary_conditions=dataclasses.replace(cfg.boundary_conditions, h_convective=hh))
            o2 = ChipletPlacementOptimizer(c2, catalog=SMALL_CATALOG, seed=0)
            o2.solver.q_map[...] = q
            vals[hh] = adjoint_sensitivities(o2.solver, beta=2.0).smooth_peak_k
        fd_h = (vals[h * (1 + eps)] - vals[h * (1 - eps)]) / (2 * h * eps)
        opt.solver.q_map[...] = q
        adj_h = adjoint_sensitivities(opt.solver, beta=2.0).grad_h
        assert abs(adj_h - fd_h) / abs(fd_h) < 1e-5


class TestSmoothPeak:
    def test_smooth_peak_within_log_n_bound(self, base):
        _, opt, q = base
        s = opt.solver
        s.q_map[...] = q
        r = adjoint_sensitivities(s, beta=2.0)
        N = s.nx * s.ny * s.nz
        assert r.smooth_peak_k >= r.true_peak_k - 1e-9
        assert r.smooth_peak_k - r.true_peak_k <= np.log(N) / 2.0 + 1e-9


from src.adjoint import MESH_STATUS, block_power_sensitivities  # noqa: E402

LAYOUT_SMALL = [(2, 2), (9, 9)]


def _power_map(opt, layout, powers):
    """Independent planar power map for the given per-block powers (W)."""
    s = opt.solver
    nx, ny, nz = s.shape
    vol = opt.cell_volume
    q = np.zeros((nx, ny, nz))
    zb = opt.z_die_start
    for idx, P in enumerate(powers):
        x0, y0 = layout[idx]
        w, d = opt.extents[idx]
        q[x0:x0 + w, y0:y0 + d, zb] += P / (w * d * vol)
    return q


class TestBlockRanking:
    @pytest.mark.parametrize("idx", [0, 1])
    def test_block_sensitivity_matches_central_difference(self, base, idx):
        _, opt, _ = base
        s = opt.solver
        powers = [blk.power_w for blk in opt.catalog]
        ranking, _ = block_power_sensitivities(opt, LAYOUT_SMALL, beta=2.0)
        entry = next(e for e in ranking if e["name"] == opt.catalog[idx].name)

        d = 1e-3  # W
        pp = list(powers); pp[idx] += d
        pm = list(powers); pm[idx] -= d
        s.q_map[...] = _power_map(opt, LAYOUT_SMALL, pp)
        Jp = adjoint_sensitivities(s, beta=2.0).smooth_peak_k
        s.q_map[...] = _power_map(opt, LAYOUT_SMALL, pm)
        Jm = adjoint_sensitivities(s, beta=2.0).smooth_peak_k
        fd = (Jp - Jm) / (2 * d)
        assert abs(entry["dJ_dP_K_per_W"] - fd) / max(abs(fd), 1e-300) < 1e-5

    def test_ranking_sorted_by_magnitude_and_labelled(self, base):
        _, opt, _ = base
        ranking, _ = block_power_sensitivities(opt, LAYOUT_SMALL, beta=2.0)
        mags = [abs(e["dJ_dP_K_per_W"]) for e in ranking]
        assert mags == sorted(mags, reverse=True)
        assert all(e["mesh_status"] == MESH_STATUS for e in ranking)
        assert MESH_STATUS.startswith("unconverged")

    def test_overlapping_layout_is_rejected(self, base):
        _, opt, _ = base
        with pytest.raises(ValueError, match="overlaps"):
            block_power_sensitivities(opt, [(2, 2), (3, 3)], beta=2.0)
