"""Stage 1 power placement (roadmap step 2): planar flip-chip default vs volumetric.
Checks what main.build_chiplet_stack deposits, not the solver's answer."""
import numpy as np
import pytest

import main as main_mod
from src.config_loader import sink_side_for  # noqa: F401  (import keeps module graph identical to main)


def _config(extra=()):
    args = main_mod.build_cli_parser().parse_args(
        ["--nx", "20", "--ny", "20", "--nz", "24", "--dx-um", "500", "--dy-um", "500",
         "--dz-um", "10", "--die-power-w", "12"] + list(extra))
    config, _ = main_mod.build_config_from_flags(args)
    return config


def _power_layers(gb, config):
    """Return the set of z-indices that carry any power, and the total power (W)."""
    g = config.grid
    cell_volume = g.dx * g.dy * g.dz
    per_layer = gb.q_map.sum(axis=(0, 1)) * cell_volume
    layers = {int(z) for z in np.nonzero(per_layer > 0)[0]}
    total = float(gb.q_map.sum() * cell_volume)
    return layers, total


class TestPlanarDefault:
    def test_default_is_planar(self):
        args = main_mod.build_cli_parser().parse_args([])
        assert args.power_placement == "planar_beol"

    def test_planar_puts_all_power_in_one_layer(self):
        config = _config()
        gb = main_mod.build_chiplet_stack(config, power_placement="planar_beol")
        layers, total = _power_layers(gb, config)
        assert len(layers) == 1
        assert total == pytest.approx(12.0, rel=1e-9)

    def test_planar_layer_is_die_bottom_face(self):
        config = _config()
        gb = main_mod.build_chiplet_stack(config, power_placement="planar_beol")
        layers, _ = _power_layers(gb, config)
        from src.config_loader import stack_extents
        assert layers == {stack_extents(config)["bump_end"]}


class TestVolumetric:
    def test_volumetric_spreads_over_die_layers(self):
        config = _config()
        gb = main_mod.build_chiplet_stack(config, power_placement="volumetric")
        layers, total = _power_layers(gb, config)
        from src.config_loader import stack_extents
        ext = stack_extents(config)
        assert layers == set(range(ext["bump_end"], ext["die_end"]))
        assert total == pytest.approx(12.0, rel=1e-9)


class TestRejects:
    def test_unknown_placement_raises(self):
        config = _config()
        with pytest.raises(main_mod.PipelineError, match="power_placement"):
            main_mod.build_chiplet_stack(config, power_placement="bogus")
