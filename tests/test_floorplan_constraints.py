"""Floorplan constraint tests. Layouts and expected violations are worked out by hand
on the stage-2 grid (dx = dy = 500 um, 40 x 40 voxels)."""
import os

import pytest

from src.config_loader import load_config
from src.floorplan_constraints import (
    ConstraintError,
    FloorplanConstraints,
    assert_floorplan_ok,
    check_floorplan,
    constraints_from_dict,
    constraints_to_dict,
)
from src.optimizer import DEFAULT_CHIPLET_CATALOG

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "stage2_config.json")

# Hand-checked layout (voxels). CPU x3..11 y10..18; GPU x22..34 y8..18;
# HBM x1..23 y18..40; NPU x25..35 y30..40. CPU/GPU/HBM edges touch at y=18.
LAYOUT = [(3, 10), (22, 8), (1, 18), (25, 30)]
EXTENTS = [(8, 8), (12, 10), (22, 22), (10, 10)]


@pytest.fixture(scope="module")
def cfg():
    return load_config(os.path.abspath(CFG_PATH))


def _check(cfg, layout=LAYOUT, extents=EXTENTS, **kw):
    return check_floorplan(layout, extents, DEFAULT_CHIPLET_CATALOG, cfg,
                           FloorplanConstraints(**kw))


class TestChecker:
    def test_legal_layout_has_no_violations(self, cfg):
        assert _check(cfg) == []

    def test_touching_blocks_legal_with_zero_spacing(self, cfg):
        assert _check(cfg, min_spacing_um=0.0) == []

    def test_spacing_violation_between_touching_blocks(self, cfg):
        problems = _check(cfg, min_spacing_um=1.0)
        assert any("CPU_Core and HBM_Memory: spacing 0.000" in p for p in problems)
        assert any("GPU_Core and HBM_Memory: spacing 0.000" in p for p in problems)

    def test_spacing_satisfied_by_distant_blocks(self, cfg):
        # GPU and NPU are 12 voxels = 6000 um apart in y; a 5000 um rule is met.
        problems = _check(cfg, min_spacing_um=5000.0)
        assert not any("GPU_Core and NPU_Accelerator" in p for p in problems)

    def test_overlap_is_always_a_violation(self, cfg):
        layout = [(3, 10), (5, 12), (1, 18), (25, 30)]  # CPU and GPU now overlap
        problems = _check(cfg, layout=layout)
        assert any("CPU_Core and GPU_Core: overlap" in p for p in problems)

    def test_out_of_bounds_reported(self, cfg):
        layout = [(35, 0), (22, 8), (1, 18), (25, 30)]  # CPU x 35..43 exceeds 40
        problems = _check(cfg, layout=layout)
        assert any(p.startswith("CPU_Core: outside die bounds") for p in problems)

    def test_keep_out_overlap_reported(self, cfg):
        # CPU occupies x 1500..5500 um, y 5000..9000 um.
        problems = _check(cfg, keep_out=((1000.0, 4000.0, 2000.0, 6000.0),))
        assert problems == ["CPU_Core: overlaps keep-out region 0"]

    def test_keep_out_clear_of_blocks(self, cfg):
        assert _check(cfg, keep_out=((20000.0, 20000.0, 21000.0, 21000.0),)) == []

    def test_fixed_position_met(self, cfg):
        assert _check(cfg, fixed=(("CPU_Core", 1500.0, 5000.0),)) == []

    def test_fixed_position_violated(self, cfg):
        problems = _check(cfg, fixed=(("CPU_Core", 1500.0, 5500.0),))
        assert len(problems) == 1 and problems[0].startswith("CPU_Core: fixed at")

    def test_fixed_unknown_block_raises(self, cfg):
        with pytest.raises(ConstraintError, match="not in the catalog"):
            _check(cfg, fixed=(("DSP_Core", 0.0, 0.0),))

    def test_assert_raises_with_all_messages(self, cfg):
        with pytest.raises(ConstraintError, match="overlap"):
            assert_floorplan_ok([(3, 10), (5, 12), (1, 18), (25, 30)], EXTENTS,
                                DEFAULT_CHIPLET_CATALOG, cfg, FloorplanConstraints())

    def test_length_mismatch_raises(self, cfg):
        with pytest.raises(ConstraintError, match="same length"):
            check_floorplan(LAYOUT[:3], EXTENTS, DEFAULT_CHIPLET_CATALOG, cfg,
                            FloorplanConstraints())


class TestConstraintValidation:
    def test_negative_spacing_rejected(self):
        with pytest.raises(ConstraintError, match="min_spacing_um"):
            FloorplanConstraints(min_spacing_um=-1.0)

    def test_inverted_keep_out_rejected(self):
        with pytest.raises(ConstraintError, match="x1 > x0"):
            FloorplanConstraints(keep_out=((5.0, 0.0, 1.0, 1.0),))

    def test_duplicate_fixed_rejected(self):
        with pytest.raises(ConstraintError, match="more than once"):
            FloorplanConstraints(fixed=(("CPU_Core", 0.0, 0.0), ("CPU_Core", 1.0, 1.0)))

    def test_unknown_dict_key_rejected(self):
        with pytest.raises(ConstraintError, match="unknown constraint keys"):
            constraints_from_dict({"min_spacing": 1.0})

    def test_malformed_fixed_item_rejected(self):
        with pytest.raises(ConstraintError, match="exactly name, x_um, y_um"):
            constraints_from_dict({"fixed": [{"name": "CPU_Core", "x_um": 0.0}]})

    def test_json_round_trip(self):
        c = FloorplanConstraints(
            min_spacing_um=250.0,
            keep_out=((1000.0, 4000.0, 2000.0, 6000.0),),
            fixed=(("CPU_Core", 1500.0, 5000.0),),
        )
        assert constraints_from_dict(constraints_to_dict(c)) == c
