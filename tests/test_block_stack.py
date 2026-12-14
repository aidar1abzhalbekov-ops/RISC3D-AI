"""Validation tests for LayerSpec and ChipletBlock.stack / power_plane.
The stack is data only in this step: no physics depends on it yet."""
import pytest

from src.optimizer import (
    DEFAULT_CHIPLET_CATALOG,
    ChipletBlock,
    LayerSpec,
    OptimizerError,
)


class TestLayerSpec:
    def test_valid_layer_accepted(self):
        ly = LayerSpec("silicon", 80.0)
        assert ly.material == "silicon" and ly.thickness_um == 80.0

    def test_unknown_material_rejected(self):
        # 'beol' is roadmap-only; it is not in MATERIALS until library step 3.
        with pytest.raises(OptimizerError, match="not in the material library"):
            LayerSpec("beol", 20.0)

    @pytest.mark.parametrize("t", [0.0, -5.0])
    def test_nonpositive_thickness_rejected(self, t):
        with pytest.raises(OptimizerError, match="thickness_um must be > 0"):
            LayerSpec("silicon", t)


class TestChipletBlockStack:
    def test_default_block_has_no_stack_and_no_plane(self):
        blk = ChipletBlock("X", 1.0, 1000.0, 1000.0)
        assert blk.stack == () and blk.power_plane is None

    def test_catalog_unchanged_by_this_step(self):
        for blk in DEFAULT_CHIPLET_CATALOG:
            assert blk.stack == () and blk.power_plane is None

    def test_valid_stack_with_plane_accepted(self):
        stack = (LayerSpec("silicon", 20.0), LayerSpec("copper", 80.0))
        blk = ChipletBlock("X", 1.0, 1000.0, 1000.0, stack=stack, power_plane=0)
        assert blk.power_plane == 0 and len(blk.stack) == 2

    def test_stack_without_plane_rejected(self):
        stack = (LayerSpec("silicon", 100.0),)
        with pytest.raises(OptimizerError, match="power_plane is required"):
            ChipletBlock("X", 1.0, 1000.0, 1000.0, stack=stack)

    @pytest.mark.parametrize("plane", [-1, 2])
    def test_plane_out_of_range_rejected(self, plane):
        stack = (LayerSpec("silicon", 20.0), LayerSpec("copper", 80.0))
        with pytest.raises(OptimizerError, match="out of range"):
            ChipletBlock("X", 1.0, 1000.0, 1000.0, stack=stack, power_plane=plane)

    def test_plane_without_stack_rejected(self):
        with pytest.raises(OptimizerError, match="without a stack"):
            ChipletBlock("X", 1.0, 1000.0, 1000.0, power_plane=0)

    def test_stack_must_be_tuple(self):
        with pytest.raises(OptimizerError, match="must be a tuple"):
            ChipletBlock("X", 1.0, 1000.0, 1000.0, stack=[LayerSpec("silicon", 10.0)], power_plane=0)

    def test_stack_entries_must_be_layerspec(self):
        with pytest.raises(OptimizerError, match="must be LayerSpec"):
            ChipletBlock("X", 1.0, 1000.0, 1000.0, stack=("silicon",), power_plane=0)
