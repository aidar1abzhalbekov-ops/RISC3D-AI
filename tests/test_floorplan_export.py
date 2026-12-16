"""Floorplan export tests. Uses a synthetic OptimizationResult with a known temperature
field, so every exported number can be checked by hand."""
import csv
import json
import os

import numpy as np
import pytest

from src.config_loader import load_config
from src.floorplan_export import (
    CSV_FIELDS,
    build_floorplan,
    export_floorplan_csv,
    export_floorplan_json,
)
from src.optimizer import (
    DEFAULT_CHIPLET_CATALOG,
    KELVIN_OFFSET,
    OptimizationResult,
    OptimizerError,
)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "stage2_config.json")


@pytest.fixture(scope="module")
def cfg():
    return load_config(os.path.abspath(CFG_PATH))


def _result(cfg, temp_c_field, layout, extents):
    g = cfg.grid
    T_k = np.asarray(temp_c_field, dtype=float) + KELVIN_OFFSET
    return OptimizationResult(
        best_layout=tuple(layout),
        best_cost=float(T_k.max() - KELVIN_OFFSET),
        best_peak_temperature_c=float(T_k.max() - KELVIN_OFFSET),
        best_temperature_k=T_k,
        history_best_cost=[1.0],
        iterations=1, accepted_moves=0, overlap_candidates=0, evaluations=1,
        catalog=DEFAULT_CHIPLET_CATALOG,
        extents=tuple(extents),
    )


def _uniform_field(cfg, value_c=30.0):
    g = cfg.grid
    return np.full((g.nx, g.ny, g.nz), value_c)


class TestBuildFloorplan:
    def test_positions_are_physical_micrometres(self, cfg):
        g = cfg.grid
        layout = [(3, 10), (22, 8), (1, 18), (25, 30)]
        extents = [(8, 8), (12, 10), (22, 22), (10, 10)]
        res = _result(cfg, _uniform_field(cfg), layout, extents)
        fp = build_floorplan(res, cfg)
        dx_um = g.dx * 1e6
        for row, (x0, y0) in zip(fp["blocks"], layout):
            assert row["x_um"] == pytest.approx(x0 * dx_um)
            assert row["y_um"] == pytest.approx(y0 * dx_um)

    def test_block_peak_matches_hand_placed_hot_cell(self, cfg):
        g = cfg.grid
        field = _uniform_field(cfg, 30.0)
        # Hot cell inside the CPU footprint, on a die layer (die starts after interposer+bump).
        z_hot = g.nz - 2
        field[4, 11, z_hot] = 88.0
        layout = [(3, 10), (22, 8), (1, 18), (25, 30)]
        extents = [(8, 8), (12, 10), (22, 22), (10, 10)]
        res = _result(cfg, field, layout, extents)
        fp = build_floorplan(res, cfg)
        assert fp["blocks"][0]["peak_c"] == pytest.approx(88.0)
        assert fp["blocks"][0]["peak_c"] > fp["blocks"][1]["peak_c"]

    def test_non_finite_temperature_rejected(self, cfg):
        field = _uniform_field(cfg, 30.0)
        field[4, 11, cfg.grid.nz - 2] = np.nan
        layout = [(3, 10), (22, 8), (1, 18), (25, 30)]
        extents = [(8, 8), (12, 10), (22, 22), (10, 10)]
        res = _result(cfg, field, layout, extents)
        with pytest.raises(OptimizerError, match="non-finite"):
            build_floorplan(res, cfg)


class TestExports:
    LAYOUT = [(3, 10), (22, 8), (1, 18), (25, 30)]
    EXT = [(8, 8), (12, 10), (22, 22), (10, 10)]

    def test_json_round_trip(self, cfg, tmp_path):
        res = _result(cfg, _uniform_field(cfg), self.LAYOUT, self.EXT)
        path = tmp_path / "fp.json"
        written = export_floorplan_json(res, cfg, str(path))
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded == written
        assert [b["name"] for b in loaded["blocks"]] == [b.name for b in DEFAULT_CHIPLET_CATALOG]
        assert sum(b["power_w"] for b in loaded["blocks"]) == pytest.approx(36.0)

    def test_csv_header_and_rows(self, cfg, tmp_path):
        res = _result(cfg, _uniform_field(cfg), self.LAYOUT, self.EXT)
        path = tmp_path / "fp.csv"
        export_floorplan_csv(res, cfg, str(path))
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert tuple(rows[0]) == CSV_FIELDS
        assert len(rows) == 1 + len(DEFAULT_CHIPLET_CATALOG)
        assert rows[1][0] == "CPU_Core"

    def test_export_creates_missing_folder(self, cfg, tmp_path):
        res = _result(cfg, _uniform_field(cfg), self.LAYOUT, self.EXT)
        path = tmp_path / "nested" / "out" / "fp.json"
        export_floorplan_json(res, cfg, str(path))
        assert path.exists()
