"""Stage 3 material library (roadmap step 3). Each new k is checked against the value
its source states, and existing entries are checked unchanged, so no result shifts."""
import pytest

from src.grid_builder import GridBuilder, K_SOLDER_TSCI, K_UNDERFILL_TSCI, MATERIALS

NEW = {
    "beol_lowk": 1.0,
    "glass_interposer": 1.0,
    "mold_compound": 1.0,
    "mold_compound_enhanced": 2.0,
    "tim_indium": 86.0,
    "tim_graphite_indium": 2.335,
}

EXISTING = {
    "silicon": 149.0,
    "copper": 400.0,
    "tim": 12.5,
    "tim_top": 5.0,
    "ambient_air": 0.026,
}


class TestNewEntries:
    @pytest.mark.parametrize("name,k", sorted(NEW.items()))
    def test_k_matches_cited_value(self, name, k):
        assert MATERIALS[name]["k"] == pytest.approx(k)

    @pytest.mark.parametrize("name", sorted(NEW))
    def test_rho_and_cp_positive(self, name):
        # The solver rejects non-positive rho*cp, so every entry must carry positive values.
        assert MATERIALS[name]["rho"] > 0
        assert MATERIALS[name]["cp"] > 0

    def test_beol_in_documented_range(self):
        # 2609.20379: effective BEOL kappa approaches 1 W/m-K, dielectric kappa <= 1.5 W/m-K.
        assert 0.0 < MATERIALS["beol_lowk"]["k"] <= 1.5

    def test_enhanced_mold_inside_cited_grade(self):
        # Panasonic high-thermal grade 1.7-2.3 W/mK.
        assert 1.7 <= MATERIALS["mold_compound_enhanced"]["k"] <= 2.3

    def test_graphite_indium_below_pure_indium(self):
        assert MATERIALS["tim_graphite_indium"]["k"] < MATERIALS["tim_indium"]["k"]


class TestExistingUnchanged:
    @pytest.mark.parametrize("name,k", sorted(EXISTING.items()))
    def test_existing_k_unchanged(self, name, k):
        assert MATERIALS[name]["k"] == pytest.approx(k)

    def test_tsci_values_still_in_registry(self):
        assert MATERIALS["solder_microbump"]["k"] == pytest.approx(K_SOLDER_TSCI)
        assert MATERIALS["underfill"]["k"] == pytest.approx(K_UNDERFILL_TSCI)


class TestAssignment:
    @pytest.mark.parametrize("name", sorted(NEW))
    def test_new_material_assigns_into_grid(self, name):
        gb = GridBuilder(config=None)
        gb.assign_region(name, z_slice=slice(0, 1))
        assert gb.kx_map[0, 0, 0] == pytest.approx(MATERIALS[name]["k"])
        assert gb.kz_map[0, 0, 0] == pytest.approx(MATERIALS[name]["k"])
