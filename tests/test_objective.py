"""Multi-objective SA cost (roadmap step 7): thermal + wirelength + constraint penalty.

The default weights must reproduce the original peak-temperature cost exactly.
Each added term is checked against a value computed by hand from the geometry.
"""
import dataclasses
import os

import numpy as np
import pytest

from src.config_loader import load_config
from src.floorplan_constraints import FloorplanConstraints
from src.optimizer import (
    ChipletBlock,
    ChipletPlacementOptimizer,
    ObjectiveWeights,
    OptimizerError,
)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "stage2_config.json")

CATALOG = (
    ChipletBlock(name="BlockA", power_w=12.0, width_um=2000, depth_um=2000),
    ChipletBlock(name="BlockB", power_w=8.0, width_um=2000, depth_um=2000),
)
LAYOUT = [(2, 2), (9, 9)]


def _cfg():
    cfg = load_config(os.path.abspath(CFG_PATH))
    return dataclasses.replace(cfg, grid=dataclasses.replace(cfg.grid, nx=16, ny=16))


def _opt(objective=None):
    return ChipletPlacementOptimizer(_cfg(), catalog=CATALOG, seed=0, objective=objective)


@pytest.fixture(scope="module")
def default_opt():
    return _opt()


class TestDefaultsUnchanged:
    def test_default_cost_equals_peak_temperature(self, default_opt):
        cost, peak, _ = default_opt._evaluate(tuple(LAYOUT))
        assert cost == peak

    def test_default_weights_have_no_extra_terms(self, default_opt):
        wl, n = default_opt._objective_terms(LAYOUT)
        assert wl == 0.0 and n == 0


class TestWirelengthTerm:
    def test_manhattan_length_matches_hand_value(self):
        # BlockA: origin (2,2) vox, 4x4 vox -> centre (4,4) vox = (2000,2000) um.
        # BlockB: origin (9,9) vox, 4x4 vox -> centre (11,11) vox = (5500,5500) um.
        # Manhattan = |2000-5500| + |2000-5500| = 7000 um = 7.0 mm.
        opt = _opt(ObjectiveWeights(nets=(("BlockA", "BlockB"),)))
        wl, _ = opt._objective_terms(LAYOUT)
        assert wl == pytest.approx(7.0, abs=1e-12)

    def test_cost_adds_weighted_wirelength(self):
        base = _opt()
        opt = _opt(ObjectiveWeights(wirelength=0.25, nets=(("BlockA", "BlockB"),)))
        c0, peak0, _ = base._evaluate(tuple(LAYOUT))
        c1, peak1, _ = opt._evaluate(tuple(LAYOUT))
        assert peak1 == pytest.approx(peak0, abs=0.0)
        assert c1 - c0 == pytest.approx(0.25 * 7.0, abs=1e-9)


class TestConstraintPenalty:
    def test_keep_out_violation_is_counted_and_weighted(self):
        # Keep-out covers BlockA's footprint (1000..3000 um), so exactly one violation.
        keep = FloorplanConstraints(keep_out=((900.0, 900.0, 3100.0, 3100.0),))
        base = _opt()
        opt = _opt(ObjectiveWeights(constraint_penalty=100.0, constraints=keep))
        _, n = opt._objective_terms(LAYOUT)
        assert n == 1
        c0, _, _ = base._evaluate(tuple(LAYOUT))
        c1, _, _ = opt._evaluate(tuple(LAYOUT))
        assert c1 - c0 == pytest.approx(100.0, abs=1e-9)

    def test_legal_layout_has_no_penalty(self):
        keep = FloorplanConstraints(keep_out=((9000.0, 9000.0, 9500.0, 9500.0),))
        opt = _opt(ObjectiveWeights(constraint_penalty=100.0, constraints=keep))
        _, n = opt._objective_terms(LAYOUT)
        assert n == 0


class TestValidation:
    @pytest.mark.parametrize("kwargs", [
        {"thermal": -1.0},
        {"wirelength": float("nan")},
        {"constraint_penalty": -0.5},
    ])
    def test_bad_weight_rejected(self, kwargs):
        with pytest.raises(OptimizerError):
            ObjectiveWeights(**kwargs)

    def test_self_net_rejected(self):
        with pytest.raises(OptimizerError, match="itself"):
            ObjectiveWeights(nets=(("BlockA", "BlockA"),))

    def test_net_to_unknown_block_rejected(self):
        with pytest.raises(OptimizerError, match="not in the catalog"):
            _opt(ObjectiveWeights(nets=(("BlockA", "Ghost"),)))


class TestSearchRespectsWirelength:
    def test_heavy_wirelength_weight_does_not_lengthen_the_best_layout(self):
        # With a 1e6 per-mm weight, any increase in best wirelength would have to be
        # paid for by a peak-temperature drop larger than the whole run's range.
        opt = _opt(ObjectiveWeights(wirelength=1e6, nets=(("BlockA", "BlockB"),)))
        wl_init, _ = opt._objective_terms(LAYOUT)
        result = opt.optimize(iterations=300, initial_layout=LAYOUT)
        wl_best, _ = opt._objective_terms(result.best_layout)
        assert wl_best <= wl_init + 1e-3
        history = result.history_best_cost
        assert all(b <= a + 1e-12 for a, b in zip(history, history[1:]))
