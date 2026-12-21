"""Thin interface resistance (roadmap step 9 support).

Reference: a bond layer resolved as three voxels of k_b. Thin model: the same stack
with those voxels removed and their resistance placed on one interface. Steady peak
temperatures must agree within a tolerance set by the discretisation (checked below).
"""
import numpy as np
import pytest

from src.interface import add_interface_resistance
from src.thermal_solver import SolverBCConfig, ThermalSolver

DX = DY = 20e-6
DZ = 0.5e-6
H = 1e6           # W/m^2K, so 1/h (1e-6) is comparable to the bond resistance
K_SI, K_B = 148.0, 1.3
NXY = 6
POWER_W = 1.0


def _arrays(layers):
    """layers: list of (k, n_cells) bottom to top."""
    kz = np.concatenate([np.full(n, k) for k, n in layers])
    nz = kz.size
    shape = (NXY, NXY, nz)
    kx = np.broadcast_to(kz, shape).copy()
    ky = kx.copy()
    kzm = kx.copy()
    rho = np.full(shape, 2000.0)
    cp = np.full(shape, 800.0)
    q = np.zeros(shape)
    q[:, :, -1] = POWER_W / (NXY * NXY * DX * DY * DZ)  # uniform top-layer source, W/m^3
    return {
        "kx_map": kx, "ky_map": ky, "kz_map": kzm,
        "rho_map": rho, "cp_map": cp, "q_map": q,
        "boundary_mask": np.zeros(shape, dtype=bool),
    }


def _bc():
    return SolverBCConfig(dx=DX, dy=DY, dz=DZ, t_ambient_k=298.15, h_convective=H, bottom_bc="robin")


def _peak_top(solver):
    T = solver.solve_steady_state(apply_result=False)
    return float(T[:, :, -1].max())


def _reference():
    # Si (3 cells), bond (3 cells), Si (3 cells)
    return ThermalSolver(_arrays([(K_SI, 3), (K_B, 3), (K_SI, 3)]), _bc())


def _thin(r_bond):
    # Si (3 cells), interface, Si (3 cells)
    s = ThermalSolver(_arrays([(K_SI, 3), (K_SI, 3)]), _bc())
    add_interface_resistance(s, k_index=2, r_per_area=r_bond)
    return s


class TestInterfaceModel:
    def test_zero_resistance_is_identity(self):
        a = _thin(0.0)
        b = ThermalSolver(_arrays([(K_SI, 3), (K_SI, 3)]), _bc())
        assert _peak_top(a) == pytest.approx(_peak_top(b), abs=0.0)

    def test_thin_model_matches_resolved_bond_within_tolerance(self):
        r_bond = 3 * DZ / K_B          # resistance of three resolved bond voxels, per area
        ref = _peak_top(_reference())
        thin = _peak_top(_thin(r_bond))
        rel = abs(thin - ref) / (ref - 298.15)   # relative to the temperature rise above ambient
        # Error from the discretisation of the resolved bond (half-cell terms) and the
        # neglected lateral conduction in the bond. Measured on this grid, see report.
        assert rel < 0.02, f"thin {thin:.4f} K vs resolved {ref:.4f} K, rise error {rel:.4%}"

    def test_resistance_raises_peak(self):
        low = _peak_top(_thin(1e-8))
        high = _peak_top(_thin(1e-6))
        assert high > low

    def test_invalid_inputs_rejected(self):
        s = ThermalSolver(_arrays([(K_SI, 3), (K_SI, 3)]), _bc())
        with pytest.raises(ValueError):
            add_interface_resistance(s, k_index=2, r_per_area=-1.0)
        with pytest.raises(ValueError):
            add_interface_resistance(s, k_index=5, r_per_area=1e-6)
