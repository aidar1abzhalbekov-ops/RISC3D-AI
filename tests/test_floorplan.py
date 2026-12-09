"""Tests for the 2D floorplan view and per-block temperature stats in src/optimizer.py.

The per-block peak is checked against an independent slice of the returned temperature
field, so a wrong die-layer range or footprint offset fails here.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config_loader import (  # noqa: E402
    BoundaryConditionsSection, GridSection, PipelineConfig, PowerSection,
    SolverSection, StackSection, VisualizationSection, stack_extents,
)
from src.optimizer import (  # noqa: E402
    ChipletBlock, ChipletPlacementOptimizer, block_temperature_stats,
    render_floorplan_report,
)

DX = 500e-6
DZ = 10e-6


def _cfg(nz=20, nx=6, ny=6) -> PipelineConfig:
    return PipelineConfig(
        grid=GridSection(nx=nx, ny=ny, nz=nz, dx=DX, dy=DX, dz=DZ),
        boundary_conditions=BoundaryConditionsSection(
            t_ambient_c=25.0, h_convective=1000.0, bottom_bc="robin",
        ),
        stack=StackSection(interposer_um=50.0, bump_um=20.0, tim1_um=20.0,
                           lid_um=50.0, tim2_um=20.0),
        power=PowerSection(die_power_w=10.0, die_footprint_frac=1.0),
        solver=SolverSection(),
        visualization=VisualizationSection(),
    )


@pytest.fixture(scope="module")
def optimized():
    cfg = _cfg()
    catalog = (
        ChipletBlock("HOT", 8.0, 1000.0, 1000.0),
        ChipletBlock("COLD", 1.0, 1000.0, 1000.0),
    )
    opt = ChipletPlacementOptimizer(cfg, catalog=catalog, seed=0)
    result = opt.optimize(iterations=5)
    return cfg, result


class TestBlockStats:
    def test_one_entry_per_block_in_catalog_order(self, optimized):
        cfg, result = optimized
        stats = block_temperature_stats(result, cfg)
        assert [s["name"] for s in stats] == ["HOT", "COLD"]

    def test_peak_matches_independent_die_slice(self, optimized):
        cfg, result = optimized
        ext = stack_extents(cfg)
        T_c = result.best_temperature_k - 273.15
        for s in block_temperature_stats(result, cfg):
            x0, y0, w, d = s["x0"], s["y0"], s["w"], s["d"]
            region = T_c[x0:x0 + w, y0:y0 + d, ext["bump_end"]:ext["die_end"]]
            assert s["peak_c"] == pytest.approx(float(region.max()), abs=1e-9)
            assert s["mean_c"] == pytest.approx(float(region.mean()), abs=1e-9)

    def test_peak_is_at_least_mean(self, optimized):
        cfg, result = optimized
        for s in block_temperature_stats(result, cfg):
            assert s["peak_c"] >= s["mean_c"]

    def test_hot_block_is_hotter_than_cold_block(self, optimized):
        cfg, result = optimized
        stats = {s["name"]: s for s in block_temperature_stats(result, cfg)}
        assert stats["HOT"]["peak_c"] > stats["COLD"]["peak_c"]


class TestFloorplanHtml:
    def test_writes_html_with_block_labels(self, optimized, tmp_path):
        pytest.importorskip("plotly")
        cfg, result = optimized
        out = tmp_path / "floorplan.html"
        path = render_floorplan_report(result, cfg, output_path=str(out))
        assert Path(path).exists()
        html = Path(path).read_text(encoding="utf-8")
        assert "RISC3D-AI floorplan" in html
        assert "HOT" in html and "COLD" in html
        assert "plotly" in html.lower()

    def test_rejects_wrong_grid_shape(self, optimized, tmp_path):
        from src.optimizer import OptimizerError
        cfg, result = optimized
        bad = _cfg(nz=24)  # different nz from the solved temperature field
        with pytest.raises(OptimizerError, match="does not match grid"):
            render_floorplan_report(result, bad, output_path=str(tmp_path / "x.html"))
