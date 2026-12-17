"""
grid_builder.py
RISC3D-AI :: 3D IC / Advanced Packaging Thermal Modeling Framework

GridBuilder discretizes heterogeneous 3D chip/package geometries (TSMC CoWoS-S,
SoIC, InFO stacks) into voxelized NumPy arrays carrying per-cell material
properties (thermal conductivity tensor, density, specific heat) and power
density (Q) for consumption by ThermalSolver.

Design notes:
- Conductivity is stored as three separate arrays (kx_map, ky_map, kz_map)
  rather than a single scalar k_map, because several layers in the stack
  (microbump+underfill composite, in particular) are strongly anisotropic:
  vertical (z) conduction through bump/TSV columns is 5-15x higher than
  lateral (xy) conduction through the surrounding low-k underfill/dielectric.
- All spatial assignment methods operate on index slices, not physical
  coordinates, to keep the hot path allocation-free and vectorized.
- Every public mutating method validates shapes/bounds before writing, and
  raises informative exceptions rather than silently corrupting the grid.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

import numpy as np

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("RISC3D-AI.GridBuilder")


# ---------------------------------------------------------------------------
# Material property database (TSMC 3D / Advanced Packaging standards)
# k values in W/m·K, rho in kg/m^3, cp in J/kg·K
# Anisotropic entries carry (kx, ky, kz); isotropic entries carry a single k
# that is broadcast to all three axes.
# ---------------------------------------------------------------------------

# Conductivities of the bump and matrix materials, from Rao et al., TSCI 27(5B),
# 2023, Table 2 (Sn2.5Ag solder 57 W/mK, underfill 0.2 W/mK).
K_SOLDER_TSCI = 57.0
K_UNDERFILL_TSCI = 0.2

# Microbump geometry. ASSUMPTION: 20 um bump diameter at 40 um pitch, a typical
# CoWoS-class microbump. Not taken from a cited source; change here to study it.
BUMP_DIAMETER_UM = 20.0
BUMP_PITCH_UM = 40.0


def bump_volume_fraction(diameter_um: float, pitch_um: float) -> float:
    """Volume fraction of solder columns in a square array of pitch p.

    The columns span the full layer thickness, so the volume fraction equals the
    area fraction pi*(d/2)^2 / p^2. Requires 0 < d <= p.
    """
    if not (0.0 < diameter_um <= pitch_um):
        raise ValueError(f"need 0 < diameter <= pitch, got d={diameter_um}, p={pitch_um}")
    return float(np.pi * (diameter_um / 2.0) ** 2 / pitch_um ** 2)


def composite_conductivity(k_bump: float, k_matrix: float, bump_fraction: float) -> Tuple[float, float]:
    """Homogenized conductivities (k_xy, k_z) of a bump-in-matrix composite.

    k_z  (vertical): the columns run through the whole layer, so vertical heat
         flows through both phases in parallel. This is the parallel form of
         Rao et al. (TSCI 2023), Eq. (2), applied to the column geometry:
         k_z = v_b k_b + (1 - v_b) k_m.
    k_xy (lateral): Maxwell-Garnett for dispersed cylinders in a matrix. This is
         a central estimate from the Maxwell-Garnett formula, not from the TSCI
         paper. The TSCI series and parallel forms bound it (see bounds below).

    Bounds on k_xy, both from TSCI Eqs. (10)-(11) applied laterally:
         series   k_xy >= 1 / (v_b/k_b + (1-v_b)/k_m)
         parallel k_xy <= v_b k_b + (1-v_b) k_m
    """
    if not (0.0 <= bump_fraction <= 1.0):
        raise ValueError(f"bump_fraction must be in [0, 1], got {bump_fraction}")
    if k_bump <= 0.0 or k_matrix <= 0.0:
        raise ValueError("conductivities must be positive")
    v = float(bump_fraction)
    k_z = v * k_bump + (1.0 - v) * k_matrix
    k_xy = k_matrix * ((k_bump + 2.0 * k_matrix) + 2.0 * v * (k_bump - k_matrix)) / (
        (k_bump + 2.0 * k_matrix) - v * (k_bump - k_matrix)
    )
    return k_xy, k_z


_V_BUMP = bump_volume_fraction(BUMP_DIAMETER_UM, BUMP_PITCH_UM)
_KXY_COMPOSITE, _KZ_COMPOSITE = composite_conductivity(K_SOLDER_TSCI, K_UNDERFILL_TSCI, _V_BUMP)

MATERIALS: Dict[str, Dict[str, float]] = {
    "silicon": {"k": 149.0, "rho": 2330.0, "cp": 712.0},
    "copper": {"k": 400.0, "rho": 8960.0, "cp": 385.0},
    "tim": {"k": 12.5, "rho": 2000.0, "cp": 1000.0},          # midpoint of 5-20 W/mK
    # Top-side package TIM (TIM1 die-to-lid and TIM2 lid-to-heatsink). ASSUMPTION: k = 5 W/mK,
    # the low end of the general TIM range 0.5-10 W/mK (USPTO 11626343). Not CoWoS-specific.
    "tim_top": {"k": 5.0, "rho": 2000.0, "cp": 1000.0},
    "solder_microbump": {"k": K_SOLDER_TSCI, "rho": 7300.0, "cp": 230.0},   # TSCI Table 2
    "underfill": {"k": K_UNDERFILL_TSCI, "rho": 1200.0, "cp": 1100.0},      # TSCI Table 2
    # Homogenized anisotropic composite (microbump array + underfill), derived from the
    # volume fraction of the bump geometry above. kx = ky lateral, kz vertical.
    "bump_underfill_composite": {
        "kx": _KXY_COMPOSITE, "ky": _KXY_COMPOSITE, "kz": _KZ_COMPOSITE,
        "rho": 3500.0,                          # volumetric mix estimate (unchanged)
        "cp": 450.0,                            # volumetric mix estimate (unchanged)
    },
    "ambient_air": {"k": 0.026, "rho": 1.2, "cp": 1005.0},

    # ------------------------------------------------------------------
    # Stage 3 library additions (roadmap step 3). Each k carries its source.
    # rho and cp are ASSUMPTIONS, not sourced: the steady solver checks that
    # rho*cp > 0 and only the transient path uses them. Source them before any
    # transient result that uses these materials is reported.
    # ------------------------------------------------------------------
    # Low-k BEOL dielectric, effective isotropic k. Source: arXiv 2609.20379 reports
    # effective BEOL kappa "approaching 1 W/m-K" with dielectric kappa <= 1.5 W/m-K.
    "beol_lowk": {"k": 1.0, "rho": 2000.0, "cp": 1000.0},
    # Glass interposer, bulk k ~1 W/mK. Source: Emerald HFF 10.1108/HFF-09-2015-0378
    # (glass has "low thermal conductivity (~1 W/m K)").
    "glass_interposer": {"k": 1.0, "rho": 2500.0, "cp": 750.0},
    # Standard epoxy mold compound, k = 1 W/mK. Source: US 10109502 ("a normal mold
    # compound component having 1 W/m-K thermal conductivity").
    "mold_compound": {"k": 1.0, "rho": 1900.0, "cp": 1000.0},
    # Thermally enhanced mold compound, k = 2.0 W/mK, midpoint of the 1.7-2.3 W/mK
    # high-thermal grade. Source: Panasonic CV3300/CV4380 product line.
    "mold_compound_enhanced": {"k": 2.0, "rho": 1900.0, "cp": 1000.0},
    # Indium TIM, bulk k = 86 W/mK. Source: Indium Corporation TIM product page. This
    # is the vendor's own figure, not an independent measurement.
    "tim_indium": {"k": 86.0, "rho": 7310.0, "cp": 233.0},
    # Graphite-in-indium composite film, apparent k = 2.335 W/mK measured at 40 psi
    # with 19.3 vol% graphite. Source: US 8334592, Example 17.
    "tim_graphite_indium": {"k": 2.335, "rho": 4000.0, "cp": 500.0},
    # Enhanced underfill: Al2O3/BN-filled epoxy at 80 wt%, k = 1.72 W/mK. Source: Polymers
    # 2021, 13(1):147 (doi:10.3390/polym13010147). Pristine epoxy is 0.22 W/mK in the same paper.
    "underfill_enhanced": {"k": 1.72, "rho": 1800.0, "cp": 1000.0},
    # Polymer gap-filler pad, k = 3.2 W/mK. Source: Parker Chomerics THERM-A-GAP PAD 30 datasheet.
    "tim_polymer_pad": {"k": 3.2, "rho": 2500.0, "cp": 1000.0},
    # HBM stack, effective anisotropic k: in-plane 100 W/mK, through-plane 7 W/mK. Source:
    # arXiv 2303.06785 (whole-device estimate from 3omega and x-ray tomography).
    "hbm_stack": {"kx": 100.0, "ky": 100.0, "kz": 7.0, "rho": 2500.0, "cp": 700.0},
}

# Spatial sanity bounds. dx/dy are in-plane cell sizes and span the die scale
# used by the Round 3 package (500 um), so only physically implausible values
# (outside 1 um .. 5 mm) are flagged. dz is the thin stack-layer spacing.
DX_DY_MIN, DX_DY_MAX = 1e-6, 5e-3
DZ_MIN, DZ_MAX = 5e-6, 20e-6
# Warn when in-plane voxels are much larger than the vertical voxel: strongly
# anisotropic cells (ratio above this) degrade iterative-solver conditioning.
ASPECT_RATIO_WARN = 100.0

BoundaryType = str  # one of: "dirichlet", "robin", "neumann"


@dataclass
class GridConfig:
    """Resolved, validated grid configuration."""
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float
    t_ambient_k: float = 298.15          # 25 degC in Kelvin
    h_convective: float = 2500.0          # W/m^2K, midpoint of 1000-5000
    bottom_bc: BoundaryType = "robin"
    top_bc: BoundaryType = "neumann"
    side_bc: BoundaryType = "neumann"

    def validate(self) -> None:
        if min(self.nx, self.ny, self.nz) <= 0:
            raise ValueError(f"Grid dimensions must be positive, got "
                              f"({self.nx}, {self.ny}, {self.nz})")
        if not (DX_DY_MIN <= self.dx <= DX_DY_MAX):
            logger.warning(
                "dx=%.3e m is outside the 1um-5mm sanity range; check units.", self.dx
            )
        if not (DX_DY_MIN <= self.dy <= DX_DY_MAX):
            logger.warning(
                "dy=%.3e m is outside the 1um-5mm sanity range; check units.", self.dy
            )
        aspect = max(self.dx, self.dy) / self.dz if self.dz > 0 else float("inf")
        if aspect > ASPECT_RATIO_WARN:
            logger.warning(
                "In-plane/vertical voxel aspect ratio is %.0f:1 (above %.0f:1); "
                "iterative solver conditioning may degrade.", aspect, ASPECT_RATIO_WARN
            )
        if not (DZ_MIN * 0.5 <= self.dz <= DZ_MAX * 2.0):
            logger.warning(
                "dz=%.3e m is outside the recommended 5-20um range.", self.dz
            )
        if self.bottom_bc not in ("dirichlet", "robin"):
            raise ValueError(f"bottom_bc must be 'dirichlet' or 'robin', got {self.bottom_bc}")
        if self.top_bc != "neumann" or self.side_bc != "neumann":
            logger.warning(
                "Top/side BC is non-adiabatic (%s/%s); confirm this is intentional.",
                self.top_bc, self.side_bc,
            )


class GridBuilderError(Exception):
    """Raised on invalid geometry assignment, config, or bounds violations."""


class GridBuilder:
    """
    Constructs and manages the voxelized 3D material/power grid for a
    TSMC-style advanced packaging thermal stack (CoWoS-S / SoIC / InFO).

    Arrays are indexed [ix, iy, iz] with ix in [0, nx), iy in [0, ny),
    iz in [0, nz). iz=0 is the bottom of the stack (heat sink interface)
    by convention; iz=nz-1 is the topmost layer.
    """

    DEFAULT_CONFIG_PATH = os.path.join("config", "simulation_config.json")

    def __init__(self, config: Optional[Union[str, Dict]] = None):
        """
        Parameters
        ----------
        config : str | dict | None
            Path to a simulation_config.json, a pre-loaded dict, or None to
            fall back to DEFAULT_CONFIG_PATH (with a hardcoded safe default
            if that file is also unavailable).
        """
        self.config: GridConfig = self._load_config(config)
        self.config.validate()

        nx, ny, nz = self.config.nx, self.config.ny, self.config.nz
        shape = (nx, ny, nz)

        # Anisotropic conductivity tensor components (W/m.K)
        self.kx_map = np.zeros(shape, dtype=np.float64)
        self.ky_map = np.zeros(shape, dtype=np.float64)
        self.kz_map = np.zeros(shape, dtype=np.float64)

        # Density (kg/m^3) and specific heat (J/kg.K)
        self.rho_map = np.zeros(shape, dtype=np.float64)
        self.cp_map = np.zeros(shape, dtype=np.float64)

        # Volumetric power generation density (W/m^3)
        self.q_map = np.zeros(shape, dtype=np.float64)

        # Boolean mask: True where a voxel has been assigned a material.
        # Used to detect un-filled ("vacuum") cells before solve.
        self._assigned_mask = np.zeros(shape, dtype=bool)

        # Boundary-face tags per voxel, populated by tag_boundaries().
        # bit0=bottom(-z), bit1=top(+z), bit2=-x, bit3=+x, bit4=-y, bit5=+y
        self.boundary_mask = np.zeros(shape, dtype=np.uint8)

        logger.info(
            "GridBuilder initialized: shape=(%d, %d, %d), dx=%.2eum dy=%.2eum dz=%.2eum",
            nx, ny, nz, self.config.dx * 1e6, self.config.dy * 1e6, self.config.dz * 1e6,
        )

    # ------------------------------------------------------------------
    # Config loading
    # ------------------------------------------------------------------
    def _load_config(self, config: Optional[Union[str, Dict]]) -> GridConfig:
        raw: Dict
        try:
            if config is None:
                if os.path.exists(self.DEFAULT_CONFIG_PATH):
                    with open(self.DEFAULT_CONFIG_PATH, "r") as f:
                        raw = json.load(f)
                    logger.info("Loaded config from %s", self.DEFAULT_CONFIG_PATH)
                else:
                    logger.warning(
                        "No config path given and %s not found; using hardcoded "
                        "fallback grid config.", self.DEFAULT_CONFIG_PATH
                    )
                    raw = {}
            elif isinstance(config, str):
                with open(config, "r") as f:
                    raw = json.load(f)
                logger.info("Loaded config from %s", config)
            elif isinstance(config, dict):
                raw = config
            else:
                raise TypeError(f"config must be str, dict, or None, got {type(config)}")
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Failed to load config (%s); falling back to defaults.", exc)
            raw = {}

        grid_section = raw.get("grid", {})
        bc_section = raw.get("boundary_conditions", {})

        return GridConfig(
            nx=int(grid_section.get("nx", 200)),
            ny=int(grid_section.get("ny", 200)),
            nz=int(grid_section.get("nz", 60)),
            dx=float(grid_section.get("dx", 25e-6)),
            dy=float(grid_section.get("dy", 25e-6)),
            dz=float(grid_section.get("dz", 10e-6)),
            t_ambient_k=float(bc_section.get("t_ambient_k", 298.15)),
            h_convective=float(bc_section.get("h_convective", 2500.0)),
            bottom_bc=bc_section.get("bottom_bc", "robin"),
            top_bc=bc_section.get("top_bc", "neumann"),
            side_bc=bc_section.get("side_bc", "neumann"),
        )

    # ------------------------------------------------------------------
    # Bounds / shape validation helpers
    # ------------------------------------------------------------------
    def _validate_slice_bounds(
        self, x_slice: slice, y_slice: slice, z_slice: slice
    ) -> Tuple[slice, slice, slice]:
        nx, ny, nz = self.config.nx, self.config.ny, self.config.nz

        def _check(s: slice, dim_size: int, name: str) -> slice:
            start = 0 if s.start is None else s.start
            stop = dim_size if s.stop is None else s.stop
            if start < 0 or stop > dim_size or start >= stop:
                raise GridBuilderError(
                    f"Invalid {name}-slice ({start}:{stop}) for dimension size {dim_size}"
                )
            return slice(start, stop)

        return (
            _check(x_slice, nx, "x"),
            _check(y_slice, ny, "y"),
            _check(z_slice, nz, "z"),
        )

    @staticmethod
    def _resolve_material(material: str) -> Dict[str, float]:
        if material not in MATERIALS:
            raise GridBuilderError(
                f"Unknown material '{material}'. Available: {sorted(MATERIALS.keys())}"
            )
        return MATERIALS[material]

    # ------------------------------------------------------------------
    # Material assignment
    # ------------------------------------------------------------------
    def assign_region(
        self,
        material: str,
        x_slice: slice = slice(None),
        y_slice: slice = slice(None),
        z_slice: slice = slice(None),
        overrides: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Assign a homogeneous (or overridden) material to a rectangular voxel
        region. Handles both isotropic materials (single 'k') and anisotropic
        materials (kx/ky/kz), e.g. 'bump_underfill_composite'.

        Parameters
        ----------
        material : str
            Key into MATERIALS.
        x_slice, y_slice, z_slice : slice
            Index-space region to fill. Defaults to full extent on that axis.
        overrides : dict, optional
            Per-call property overrides, e.g. {"k": 8.0} to set a specific
            TIM conductivity within its 5-20 W/mK spec range, or
            {"kz": 22.0, "kx": 2.5, "ky": 2.5} for the composite layer.
        """
        try:
            xs, ys, zs = self._validate_slice_bounds(x_slice, y_slice, z_slice)
            props = dict(self._resolve_material(material))
            if overrides:
                props.update(overrides)

            if "k" in props:
                kx = ky = kz = float(props["k"])
            else:
                required = {"kx", "ky", "kz"}
                missing = required - props.keys()
                if missing:
                    raise GridBuilderError(
                        f"Material '{material}' missing anisotropic keys: {missing}"
                    )
                kx, ky, kz = float(props["kx"]), float(props["ky"]), float(props["kz"])

            if "rho" not in props or "cp" not in props:
                raise GridBuilderError(f"Material '{material}' missing rho/cp definition.")

            self.kx_map[xs, ys, zs] = kx
            self.ky_map[xs, ys, zs] = ky
            self.kz_map[xs, ys, zs] = kz
            self.rho_map[xs, ys, zs] = float(props["rho"])
            self.cp_map[xs, ys, zs] = float(props["cp"])
            self._assigned_mask[xs, ys, zs] = True

            logger.info(
                "Assigned '%s' to region x[%s:%s] y[%s:%s] z[%s:%s] "
                "(kx=%.2f ky=%.2f kz=%.2f W/mK)",
                material, xs.start, xs.stop, ys.start, ys.stop, zs.start, zs.stop,
                kx, ky, kz,
            )
        except GridBuilderError:
            raise
        except Exception as exc:  # noqa: BLE001 - convert any unexpected failure
            raise GridBuilderError(f"assign_region failed for material '{material}': {exc}") from exc

    def assign_layer(self, z_index: Union[int, slice], material: str,
                      overrides: Optional[Dict[str, float]] = None) -> None:
        """Convenience wrapper: assign a material across the full x,y extent
        at a given z-layer (or z-range), matching the CoWoS-S stack layers
        (heat sink / TIM / chiplets / microbump+underfill / interposer /
        substrate)."""
        z_slice = z_index if isinstance(z_index, slice) else slice(z_index, z_index + 1)
        self.assign_region(material, slice(None), slice(None), z_slice, overrides)

    def add_power_source(
        self,
        power_watts: float,
        x_slice: slice,
        y_slice: slice,
        z_slice: slice,
        additive: bool = True,
    ) -> None:
        """
        Distribute a lumped power value (W) uniformly across the voxel volume
        of the given region, converting to volumetric power density Q (W/m^3).

        Parameters
        ----------
        power_watts : float
            Total power dissipated by this die/region (e.g. logic compute
            die or HBM stack), must be >= 0.
        additive : bool
            If True, adds to existing Q in the region (for overlapping/
            multi-source superposition). If False, overwrites.
        """
        if power_watts < 0:
            raise GridBuilderError(f"power_watts must be >= 0, got {power_watts}")

        try:
            xs, ys, zs = self._validate_slice_bounds(x_slice, y_slice, z_slice)
            n_cells = (xs.stop - xs.start) * (ys.stop - ys.start) * (zs.stop - zs.start)
            if n_cells <= 0:
                raise GridBuilderError("Power source region has zero volume.")

            cell_volume = self.config.dx * self.config.dy * self.config.dz
            region_volume = n_cells * cell_volume
            if region_volume <= 0:
                raise GridBuilderError("Computed region volume is non-positive.")

            q_density = power_watts / region_volume  # W/m^3

            if additive:
                self.q_map[xs, ys, zs] += q_density
            else:
                self.q_map[xs, ys, zs] = q_density

            logger.info(
                "Applied power source: %.4f W over %d cells (region_vol=%.3e m^3) "
                "-> Q=%.4e W/m^3 (%s)",
                power_watts, n_cells, region_volume, q_density,
                "additive" if additive else "overwrite",
            )
        except GridBuilderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise GridBuilderError(f"add_power_source failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Boundary tagging
    # ------------------------------------------------------------------
    def tag_boundaries(self) -> None:
        """
        Populate boundary_mask with face flags for voxels adjacent to the
        6 outer faces of the domain, so ThermalSolver can apply the correct
        Dirichlet/Robin (bottom) or Neumann (top/sides) BC without re-deriving
        adjacency at solve time.
        """
        self.boundary_mask[:, :, :] = 0
        self.boundary_mask[:, :, 0] |= 0b000001         # bottom (-z): sink interface
        self.boundary_mask[:, :, -1] |= 0b000010        # top (+z): adiabatic
        self.boundary_mask[0, :, :] |= 0b000100         # -x side
        self.boundary_mask[-1, :, :] |= 0b001000        # +x side
        self.boundary_mask[:, 0, :] |= 0b010000         # -y side
        self.boundary_mask[:, -1, :] |= 0b100000        # +y side
        logger.info("Boundary mask tagged for all 6 domain faces.")

    # ------------------------------------------------------------------
    # Validation / diagnostics
    # ------------------------------------------------------------------
    def validate_grid(self, raise_on_unassigned: bool = True) -> None:
        """
        Sanity-check the fully assembled grid prior to handing off to
        ThermalSolver: no unfilled voxels, no non-physical (<=0) k/rho/cp,
        no NaN/Inf contamination.
        """
        unassigned = int(np.count_nonzero(~self._assigned_mask))
        if unassigned > 0:
            msg = f"{unassigned} voxels have no assigned material."
            if raise_on_unassigned:
                raise GridBuilderError(msg)
            logger.warning(msg)

        for name, arr in (
            ("kx_map", self.kx_map), ("ky_map", self.ky_map), ("kz_map", self.kz_map),
            ("rho_map", self.rho_map), ("cp_map", self.cp_map),
        ):
            if not np.all(np.isfinite(arr)):
                raise GridBuilderError(f"{name} contains NaN/Inf values.")
            assigned_vals = arr[self._assigned_mask]
            if assigned_vals.size and np.any(assigned_vals <= 0):
                raise GridBuilderError(f"{name} contains non-physical (<=0) values in assigned cells.")

        if not np.all(np.isfinite(self.q_map)):
            raise GridBuilderError("q_map contains NaN/Inf values.")

        logger.info("Grid validation passed: shape=%s, unassigned_cells=%d",
                    self.kx_map.shape, unassigned)

    def get_max_diffusivity_per_axis(self) -> Dict[str, float]:
        """
        Returns max(k_axis / (rho*cp)) per axis across assigned cells — the
        quantity ThermalSolver needs (combined with dx/dy/dz) to compute the
        per-cell CFL-limited explicit timestep bound:

            dt <= 1 / [2*(alpha_x/dx^2 + alpha_y/dy^2 + alpha_z/dz^2)]
        """
        mask = self._assigned_mask & (self.rho_map > 0) & (self.cp_map > 0)
        if not np.any(mask):
            raise GridBuilderError("No assigned cells with valid rho/cp; cannot compute diffusivity.")
        denom = self.rho_map[mask] * self.cp_map[mask]
        return {
            "alpha_x_max": float(np.max(self.kx_map[mask] / denom)),
            "alpha_y_max": float(np.max(self.ky_map[mask] / denom)),
            "alpha_z_max": float(np.max(self.kz_map[mask] / denom)),
        }

    def compute_cfl_dt(self, safety_factor: float = 0.9) -> float:
        """
        Computes the maximum stable explicit-FDM timestep (seconds) given the
        current material assignment and grid spacing, per the anisotropic
        7-point-stencil CFL bound, scaled by a safety factor (<1.0) for
        numerical margin.
        """
        if not (0.0 < safety_factor <= 1.0):
            raise GridBuilderError(f"safety_factor must be in (0, 1], got {safety_factor}")
        alpha = self.get_max_diffusivity_per_axis()
        dx2, dy2, dz2 = self.config.dx ** 2, self.config.dy ** 2, self.config.dz ** 2
        denom = 2.0 * (
            alpha["alpha_x_max"] / dx2 + alpha["alpha_y_max"] / dy2 + alpha["alpha_z_max"] / dz2
        )
        if denom <= 0:
            raise GridBuilderError("Non-positive CFL denominator; check material/grid assignment.")
        dt_max = 1.0 / denom
        dt_safe = dt_max * safety_factor
        logger.info("CFL dt_max=%.4e s, safety_factor=%.2f -> dt_used=%.4e s",
                    dt_max, safety_factor, dt_safe)
        return dt_safe

    def hotspot_candidates_mask(self, temperature_field: np.ndarray, threshold_c: float = 85.0) -> np.ndarray:
        """
        Given a T[x,y,z] array in degrees C (same shape as internal grids),
        returns a boolean mask of cells exceeding threshold_c, per the
        EDA hotspot-detection requirement.
        """
        if temperature_field.shape != self.kx_map.shape:
            raise GridBuilderError(
                f"temperature_field shape {temperature_field.shape} does not match "
                f"grid shape {self.kx_map.shape}"
            )
        if not np.all(np.isfinite(temperature_field)):
            raise GridBuilderError("temperature_field contains NaN/Inf values.")
        return temperature_field > threshold_c

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_arrays(self) -> Dict[str, np.ndarray]:
        """Bundle all grid arrays for handoff to ThermalSolver."""
        return {
            "kx_map": self.kx_map,
            "ky_map": self.ky_map,
            "kz_map": self.kz_map,
            "rho_map": self.rho_map,
            "cp_map": self.cp_map,
            "q_map": self.q_map,
            "boundary_mask": self.boundary_mask,
            "assigned_mask": self._assigned_mask,
        }

    def save_npz(self, filepath: str) -> None:
        """Persist the assembled grid to a compressed .npz for solver reuse."""
        try:
            os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
            np.savez_compressed(filepath, **self.export_arrays())
            logger.info("Saved grid arrays to %s", filepath)
        except OSError as exc:
            raise GridBuilderError(f"Failed to save grid to '{filepath}': {exc}") from exc


# ---------------------------------------------------------------------------
# Example CoWoS-S stack builder (reference construction, not executed on import)
# ---------------------------------------------------------------------------

def build_cowos_s_reference_stack(gb: GridBuilder) -> None:
    """
    Reference helper wiring GridBuilder calls to the 6-layer CoWoS-S stack
    described in the TSMC packaging architecture reference:
      z=0            substrate/C4
      z=1..n_interposer   passive Si interposer (Cu routing homogenized as Si bulk)
      z=next block   microbump + underfill composite (anisotropic)
      z=next block   top chiplets (logic + HBM) -- Si bulk, power sources added separately
      z=next block   TIM
      z=top          heat sink / cold plate boundary (tagged, not power-bearing)
    Layer thicknesses must be pre-mapped to z-index ranges by the caller
    based on config/simulation_config.json layer definitions.
    """
    nz = gb.config.nz
    # Example fixed split; production use should read layer boundaries from config.
    z_substrate = slice(0, 1)
    z_interposer = slice(1, nz // 5)
    z_bump_underfill = slice(nz // 5, 2 * nz // 5)
    z_chiplet = slice(2 * nz // 5, 4 * nz // 5)
    z_tim = slice(4 * nz // 5, nz - 1)
    z_heatsink = slice(nz - 1, nz)

    gb.assign_layer(z_substrate, "copper")
    gb.assign_layer(z_interposer, "silicon")
    gb.assign_layer(z_bump_underfill, "bump_underfill_composite")
    gb.assign_layer(z_chiplet, "silicon")
    gb.assign_layer(z_tim, "tim")
    gb.assign_layer(z_heatsink, "copper")
    gb.tag_boundaries()


if __name__ == "__main__":
    # Minimal smoke test / usage demonstration.
    gb = GridBuilder(config={"grid": {"nx": 40, "ny": 40, "nz": 30,
                                       "dx": 25e-6, "dy": 25e-6, "dz": 10e-6}})
    build_cowos_s_reference_stack(gb)
    gb.add_power_source(power_watts=15.0,
                        x_slice=slice(10, 30), y_slice=slice(10, 30),
                        z_slice=slice(2 * gb.config.nz // 5, 4 * gb.config.nz // 5))
    gb.validate_grid()
    dt = gb.compute_cfl_dt(safety_factor=0.9)
    print(f"Stable explicit dt: {dt:.4e} s")
