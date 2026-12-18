"""Per-block stacks applied to the final layout (roadmap step 2). The search is not
changed; these tests cover solve_with_block_stacks() and stack_voxel_counts()."""
import dataclasses
import os

import pytest

from src.config_loader import load_config
from src.optimizer import (
    ChipletPlacementOptimizer,
    DEFAULT_CHIPLET_CATALOG,
    LayerSpec,
    OptimizerError,
    solve_with_block_stacks,
    stack_voxel_counts,
)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "stage2_config.json")
LAYOUT = [(3, 10), (22, 8), (1, 18), (25, 30)]


@pytest.fixture(scope="module")
def cfg():
    return load_config(os.path.abspath(CFG_PATH))


@pytest.fixture(scope="module")
def baseline(cfg):
    opt = ChipletPlacementOptimizer(cfg, seed=0)
    _, peak_c, _ = opt._evaluate(tuple(LAYOUT))
    return opt, peak_c


def _stacked_catalog(cpu_stack_um=(("beol_lowk", 20.0), ("silicon", 80.0))):
    cpu = dataclasses.replace(
        DEFAULT_CHIPLET_CATALOG[0],
        stack=tuple(LayerSpec(m, t) for m, t in cpu_stack_um),
        power_plane=0,
    )
    return (cpu,) + tuple(DEFAULT_CHIPLET_CATALOG[1:])


class TestUnstackedMatchesSearch:
    def test_no_stacks_reproduces_planar_search_peak(self, baseline):
        opt, peak_c = baseline
        res = solve_with_block_stacks(opt, LAYOUT)
        assert res["peak_c"] == pytest.approx(peak_c, abs=1e-6)


class TestStackedCpu:
    def test_low_k_beol_under_source_raises_peak(self, cfg, baseline):
        _, peak_base = baseline
        opt = ChipletPlacementOptimizer(cfg, catalog=_stacked_catalog(), seed=0)
        res = solve_with_block_stacks(opt, LAYOUT)
        assert res["peak_c"] == res["peak_c"]          # finite, not NaN
        assert res["peak_c"] > peak_base               # a low-k layer between source and Si adds resistance


class TestRejects:
    def test_stack_thickness_must_match_die(self, cfg):
        opt = ChipletPlacementOptimizer(
            cfg, catalog=_stacked_catalog((("beol_lowk", 20.0), ("silicon", 70.0))), seed=0)
        with pytest.raises(OptimizerError, match="die is"):
            solve_with_block_stacks(opt, LAYOUT)

    def test_thickness_must_be_whole_voxels(self):
        with pytest.raises(OptimizerError, match="whole"):
            stack_voxel_counts([LayerSpec("silicon", 15.0)], dz=10e-6)

    def test_whole_voxel_counts(self):
        assert stack_voxel_counts([LayerSpec("beol_lowk", 20.0), LayerSpec("silicon", 80.0)], dz=10e-6) == [2, 8]
