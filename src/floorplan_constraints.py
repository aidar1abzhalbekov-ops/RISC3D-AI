"""Floorplan constraints (Stage 3 roadmap step 4, second half).

Declarative constraints on a chiplet floorplan, plus a checker that reports every
violation in a given layout. Pure geometry: it reads the layout and grid and never
touches the thermal solver. Not yet used by the SA search (roadmap step 7).

Conventions
- A block occupies the half-open voxel rectangle [x0, x0+w) x [y0, y0+d).
- Keep-out rectangles and fixed positions are in micrometres, converted with the
  grid's dx and dy. Touching edges (zero gap) are legal unless min_spacing_um > 0.
- Overlap is always a violation, whatever min_spacing_um is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from src.config_loader import PipelineConfig

Rect = Tuple[float, float, float, float]  # x0_um, y0_um, x1_um, y1_um
FIXED_TOL_UM = 1e-6


class ConstraintError(ValueError):
    """Raised for malformed constraints, or a layout the checker cannot interpret."""


@dataclass(frozen=True)
class FloorplanConstraints:
    min_spacing_um: float = 0.0
    keep_out: Tuple[Rect, ...] = ()
    fixed: Tuple[Tuple[str, float, float], ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_spacing_um) or self.min_spacing_um < 0:
            raise ConstraintError(
                f"min_spacing_um must be finite and >= 0, got {self.min_spacing_um}")
        for r in self.keep_out:
            if len(r) != 4 or not all(math.isfinite(v) for v in r):
                raise ConstraintError(f"keep_out rectangle needs 4 finite values: {r}")
            x0, y0, x1, y1 = r
            if not (x1 > x0 and y1 > y0):
                raise ConstraintError(f"keep_out rectangle needs x1 > x0 and y1 > y0: {r}")
        names = [n for n, _, _ in self.fixed]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ConstraintError(f"fixed position given more than once for: {dupes}")
        for n, x, y in self.fixed:
            if not (math.isfinite(x) and math.isfinite(y)) or x < 0 or y < 0:
                raise ConstraintError(f"fixed position for {n!r} must be finite and >= 0")


def check_floorplan(
    layout: Sequence[Tuple[int, int]],
    extents: Sequence[Tuple[int, int]],
    catalog: Sequence[Any],
    config: PipelineConfig,
    constraints: FloorplanConstraints,
) -> List[str]:
    """Return every violation as a readable string. An empty list means the layout is legal."""
    g = config.grid
    if not (len(layout) == len(extents) == len(catalog)):
        raise ConstraintError("layout, extents and catalog must have the same length")
    names = [blk.name for blk in catalog]
    if len(set(names)) != len(names):
        raise ConstraintError(f"catalog block names must be unique: {names}")
    for n, _, _ in constraints.fixed:
        if n not in names:
            raise ConstraintError(f"fixed block {n!r} is not in the catalog")

    dx_um = g.dx * 1e6
    dy_um = g.dy * 1e6
    violations: List[str] = []
    rects: Dict[str, Rect] = {}
    for blk, (x0, y0), (w, d) in zip(catalog, layout, extents):
        if x0 < 0 or y0 < 0 or x0 + w > g.nx or y0 + d > g.ny:
            violations.append(
                f"{blk.name}: outside die bounds (voxel x {x0}..{x0 + w}, y {y0}..{y0 + d}; "
                f"die {g.nx} x {g.ny})")
        rects[blk.name] = (x0 * dx_um, y0 * dy_um, (x0 + w) * dx_um, (y0 + d) * dy_um)

    for name, (X0, Y0, X1, Y1) in rects.items():
        for k, (kx0, ky0, kx1, ky1) in enumerate(constraints.keep_out):
            if X0 < kx1 and kx0 < X1 and Y0 < ky1 and ky0 < Y1:
                violations.append(f"{name}: overlaps keep-out region {k}")

    ordered = list(rects.items())
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            na, a = ordered[i]
            nb, b = ordered[j]
            gx = max(b[0] - a[2], a[0] - b[2])
            gy = max(b[1] - a[3], a[1] - b[3])
            if gx < 0 and gy < 0:
                violations.append(f"{na} and {nb}: overlap")
            elif constraints.min_spacing_um > 0:
                dist = math.hypot(max(gx, 0.0), max(gy, 0.0))
                if dist < constraints.min_spacing_um - 1e-9:
                    violations.append(
                        f"{na} and {nb}: spacing {dist:.3f} um < required "
                        f"{constraints.min_spacing_um:.3f} um")

    for n, fx, fy in constraints.fixed:
        X0, Y0, _, _ = rects[n]
        if abs(X0 - fx) > FIXED_TOL_UM or abs(Y0 - fy) > FIXED_TOL_UM:
            violations.append(
                f"{n}: fixed at ({fx:.3f}, {fy:.3f}) um but placed at ({X0:.3f}, {Y0:.3f}) um")
    return violations


def assert_floorplan_ok(layout, extents, catalog, config, constraints) -> None:
    problems = check_floorplan(layout, extents, catalog, config, constraints)
    if problems:
        raise ConstraintError("; ".join(problems))


def constraints_to_dict(c: FloorplanConstraints) -> Dict[str, Any]:
    return {
        "min_spacing_um": c.min_spacing_um,
        "keep_out": [list(r) for r in c.keep_out],
        "fixed": [{"name": n, "x_um": x, "y_um": y} for n, x, y in c.fixed],
    }


def constraints_from_dict(d: Dict[str, Any]) -> FloorplanConstraints:
    allowed = {"min_spacing_um", "keep_out", "fixed"}
    unknown = set(d) - allowed
    if unknown:
        raise ConstraintError(f"unknown constraint keys: {sorted(unknown)}")
    try:
        keep_out = tuple(tuple(float(v) for v in r) for r in d.get("keep_out", []))
        fixed = []
        for item in d.get("fixed", []):
            if set(item) != {"name", "x_um", "y_um"}:
                raise ConstraintError(f"fixed item needs exactly name, x_um, y_um: {item}")
            fixed.append((str(item["name"]), float(item["x_um"]), float(item["y_um"])))
        return FloorplanConstraints(
            min_spacing_um=float(d.get("min_spacing_um", 0.0)),
            keep_out=keep_out,
            fixed=tuple(fixed),
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ConstraintError):
            raise
        raise ConstraintError(f"malformed constraint data: {exc}") from exc
