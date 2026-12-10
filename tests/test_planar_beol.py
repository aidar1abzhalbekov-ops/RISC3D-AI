"""
tests/test_planar_beol.py
RISC3D-AI :: Stage 3 step 2 -- planar flip-chip power placement in the optimizer.

Power placement is an option on ChipletPlacementOptimizer:
  "volumetric"  (default) block power spread through the die thickness, unchanged.
  "planar_beol" block power in one voxel layer at the die's bottom face, where the
                BEOL sits on the bump side (flip-chip). One dz-thick layer is the
                sub-grid approximation of the ~1 um BEOL.

Coverage:
  1. Invalid placement name is rejected.
  2. Power map deposits exactly the authored power, for both placements.
  3. Planar power lives in one layer at z_die_start; volumetric spans the die.
  4. Steady-state energy balance: heat leaving the sink equals total power.
  5. Hotspot location: planar peak at the BEOL layer; volumetric peak at the die top.
  6. On this geometry the planar peak is not hotter than the volumetric peak.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config_loader import (
    BoundaryConditionsSection,
    GridSection,
    PipelineConfig,
    PowerSection,
    SolverSection,
    StackSection,
    VisualizationSection,
)
from src.optimizer import ChipletBlock, ChipletPlacementOptimizer, OptimizerError


def _config(nx: int = 20, ny: int = 20, nz: int = 12, dx_um: float = 500.0,
            dz_um: float = 10.0, h: float = 1000.0) -> PipelineConfig:
    return PipelineConfig(
        grid=GridSection(nx=nx, ny=ny, nz=nz,
                         dx=dx_um * 1e-6, dy=dx_um * 1e-6, dz=dz_um * 1e-6),
        boundary_conditions=BoundaryConditionsSection(
            t_ambient_c=25.0, h_convective=h, bottom_bc="robin"),
        stack=StackSection(interposer_um=40.0, bump_um=20.0),
        power=PowerSection(die_power_w=0.0, die_footprint_frac=0.5),
        solver=SolverSection(),
        visualization=VisualizationSection(),
    )


CATALOG = (
    ChipletBlock("A", power_w=10.0, width_um=2000, depth_um=2000),
    ChipletBlock("B", power_w=5.0, width_um=3000, depth_um=2000),
)
LAYOUT = ((2, 2), (11, 12))


def _optimizer(placement: str) -> ChipletPlacementOptimizer:
    return ChipletPlacementOptimizer(_config(), catalog=CATALOG, seed=0,
                                     power_placement=placement)


def test_invalid_placement_rejected():
    with pytest.raises(OptimizerError, match="power_placement"):
        _optimizer("sideways")


@pytest.mark.parametrize("placement", ["volumetric", "planar_beol"])
def test_power_map_deposits_authored_power(placement):
    opt = _optimizer(placement)
    q = opt._power_map(LAYOUT)
    total = float((q * opt.cell_volume).sum())
    assert total == pytest.approx(15.0, rel=1e-12)


def test_planar_power_is_one_bottom_layer():
    opt = _optimizer("planar_beol")
    q = opt._power_map(LAYOUT)
    nonzero_layers = np.flatnonzero(q.sum(axis=(0, 1)) > 0)
    assert nonzero_layers.tolist() == [opt.z_die_start]


def test_volumetric_power_spans_die_thickness():
    opt = _optimizer("volumetric")
    q = opt._power_map(LAYOUT)
    nonzero_layers = np.flatnonzero(q.sum(axis=(0, 1)) > 0)
    assert nonzero_layers.tolist() == list(range(opt.z_die_start, opt.z_die_end))


@pytest.mark.parametrize("placement", ["volumetric", "planar_beol"])
def test_energy_balance_closes_through_sink(placement):
    opt = _optimizer(placement)
    _, peak, T = opt._evaluate(LAYOUT)
    assert peak is not None
    cfg = opt.config
    tamb_k = cfg.boundary_conditions.t_ambient_c + 273.15
    h = cfg.boundary_conditions.h_convective
    out_w = float((h * (T[:, :, 0] - tamb_k) * opt.dx * opt.dy).sum())
    assert out_w == pytest.approx(15.0, rel=1e-4)


def test_hotspot_location_follows_placement():
    planar = _optimizer("planar_beol")
    vol = _optimizer("volumetric")
    _, _, T_p = planar._evaluate(LAYOUT)
    _, _, T_v = vol._evaluate(LAYOUT)
    z_p = int(np.unravel_index(np.argmax(T_p), T_p.shape)[2])
    z_v = int(np.unravel_index(np.argmax(T_v), T_v.shape)[2])
    assert z_p == planar.z_die_start
    assert z_v == vol.z_die_end - 1


def test_planar_peak_not_hotter_on_this_geometry():
    _, peak_p, _ = _optimizer("planar_beol")._evaluate(LAYOUT)
    _, peak_v, _ = _optimizer("volumetric")._evaluate(LAYOUT)
    assert peak_p <= peak_v + 1e-6
