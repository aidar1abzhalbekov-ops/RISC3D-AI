"""Advisor text (roadmap step 8).

Turns the adjoint sensitivities (steps 5-6) into plain-language statements. Every
numeric statement carries its mesh status, and the report carries the validation
status. Nothing here is a recommendation the solver has not quantified: each line
is a derivative or a peak value, and the text only says which way it points.

Validation status: the solver is verified, not validated. Until it matches measured
silicon (VALIDATION_PLAN step 5), every line says so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

from src.adjoint import MESH_STATUS, block_power_sensitivities

KELVIN_OFFSET = 273.15
VALIDATION_STATUS = "verified, not validated"
SHORT_MESH_TAG = "[unconverged: single mesh]"


@dataclass(frozen=True)
class AdvisorReport:
    lines: List[str]
    validation_status: str
    mesh_status: str


def _sign(x: float) -> str:
    return f"{x:+.4f}"


def advisor_report(optimizer, layout, beta: float = 2.0) -> AdvisorReport:
    """Build the advisor report for one fixed layout.

    Every line that contains a number ends with the mesh tag. The header names the
    validation status, so no report can be read as validated.
    """
    ranking, result = block_power_sensitivities(optimizer, layout, beta=beta)
    N = optimizer.solver.nx * optimizer.solver.ny * optimizer.solver.nz
    bound = math.log(N) / beta

    lines: List[str] = []
    lines.append(f"Thermal advice. Status: {VALIDATION_STATUS}. Mesh: {MESH_STATUS}.")
    lines.append(
        f"Peak temperature {result.true_peak_k - KELVIN_OFFSET:.2f} C "
        f"(smooth surrogate {result.smooth_peak_k - KELVIN_OFFSET:.2f} C, "
        f"gap up to {bound:.2f} K). {SHORT_MESH_TAG}"
    )
    for e in ranking:
        direction = "raises" if e["dJ_dP_K_per_W"] > 0 else "lowers"
        lines.append(
            f"{e['name']} ({e['power_w']:.2f} W): adding 1 W {direction} the smooth peak by "
            f"{abs(e['dJ_dP_K_per_W']):.4f} K. {SHORT_MESH_TAG}"
        )
    if ranking:
        top = ranking[0]
        lines.append(
            f"Largest per-watt lever in this layout: {top['name']} "
            f"({_sign(top['dJ_dP_K_per_W'])} K/W). {SHORT_MESH_TAG}"
        )
    if result.grad_h is not None:
        lines.append(
            f"Raising the convective coefficient h by 1 W/m2K changes the smooth peak by "
            f"{_sign(result.grad_h)} K. {SHORT_MESH_TAG}"
        )
    lines.append(
        "Only quantified statements appear above. Convergence is not established; "
        "see the roadmap convergence step."
    )
    return AdvisorReport(lines=lines, validation_status=VALIDATION_STATUS, mesh_status=MESH_STATUS)
