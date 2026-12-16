"""Floorplan export (Stage 3 roadmap step 4): the optimized layout as JSON or CSV.

One row per chiplet with physical position (micrometres, from voxel origin * dx),
footprint, power, and per-block peak/mean temperature over the die layers. Pure
output: it reads an OptimizationResult and the PipelineConfig, and changes neither.
"""
from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Dict, List

from src.config_loader import PipelineConfig
from src.optimizer import OptimizationResult, OptimizerError, block_temperature_stats

CSV_FIELDS = (
    "name", "power_w", "x_um", "y_um", "width_um", "depth_um",
    "x_voxel", "y_voxel", "w_voxel", "d_voxel", "peak_c", "mean_c",
)


def build_floorplan(result: OptimizationResult, config: PipelineConfig) -> Dict[str, Any]:
    """Return the floorplan as a plain dict. Raises OptimizerError on non-finite values."""
    g = config.grid
    dx_um = g.dx * 1e6
    dy_um = g.dy * 1e6
    stats = block_temperature_stats(result, config)
    blocks: List[Dict[str, Any]] = []
    for blk, s in zip(result.catalog, stats):
        row = {
            "name": blk.name,
            "power_w": float(blk.power_w),
            "x_um": s["x0"] * dx_um,
            "y_um": s["y0"] * dy_um,
            "width_um": float(blk.width_um),
            "depth_um": float(blk.depth_um),
            "x_voxel": int(s["x0"]), "y_voxel": int(s["y0"]),
            "w_voxel": int(s["w"]), "d_voxel": int(s["d"]),
            "peak_c": s["peak_c"], "mean_c": s["mean_c"],
        }
        for key in ("x_um", "y_um", "peak_c", "mean_c", "power_w"):
            if not math.isfinite(row[key]):
                raise OptimizerError(f"{blk.name}: non-finite {key}={row[key]}")
        blocks.append(row)
    return {
        "grid": {"nx": g.nx, "ny": g.ny, "nz": g.nz, "dx_um": dx_um, "dy_um": dy_um,
                 "dz_um": g.dz * 1e6},
        "best_peak_c": float(result.best_peak_temperature_c),
        "blocks": blocks,
    }


def export_floorplan_json(result: OptimizationResult, config: PipelineConfig, path: str) -> Dict[str, Any]:
    fp = build_floorplan(result, config)
    _ensure_dir(path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(fp, fh, indent=2)
    return fp


def export_floorplan_csv(result: OptimizationResult, config: PipelineConfig, path: str) -> Dict[str, Any]:
    fp = build_floorplan(result, config)
    _ensure_dir(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in fp["blocks"]:
            writer.writerow({k: row[k] for k in CSV_FIELDS})
    return fp


def _ensure_dir(path: str) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
