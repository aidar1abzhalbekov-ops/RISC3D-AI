"""Advisor text (roadmap step 8): every number carries its status, nothing reads as validated."""
import dataclasses
import os
import re

import numpy as np
import pytest

from src.adjoint import block_power_sensitivities, MESH_STATUS
from src.advisor import advisor_report, VALIDATION_STATUS, SHORT_MESH_TAG
from src.config_loader import load_config
from src.optimizer import ChipletBlock, ChipletPlacementOptimizer

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "configs", "stage2_config.json")
CATALOG = (
    ChipletBlock(name="BlockA", power_w=12.0, width_um=2000, depth_um=2000),
    ChipletBlock(name="BlockB", power_w=8.0, width_um=2000, depth_um=2000),
)
LAYOUT = [(2, 2), (9, 9)]


@pytest.fixture(scope="module")
def opt():
    cfg = load_config(os.path.abspath(CFG_PATH))
    cfg = dataclasses.replace(cfg, grid=dataclasses.replace(cfg.grid, nx=16, ny=16))
    return ChipletPlacementOptimizer(cfg, catalog=CATALOG, seed=0)


@pytest.fixture(scope="module")
def report(opt):
    return advisor_report(opt, LAYOUT, beta=2.0)


class TestStatusLabels:
    def test_header_states_validation_status(self, report):
        assert VALIDATION_STATUS in report.lines[0]
        assert "verified, not validated" in report.lines[0]

    def test_every_numeric_line_carries_mesh_tag(self, report):
        for line in report.lines:
            if re.search(r"\d", line):
                assert SHORT_MESH_TAG in line or MESH_STATUS in line, line

    def test_no_line_claims_validation_or_convergence(self, report):
        text = " ".join(report.lines).lower()
        assert "validated against" not in text
        assert not re.search(r"\bconverged\b", text)


class TestNumbersMatchSolver:
    def test_block_lines_match_ranking(self, opt, report):
        ranking, _ = block_power_sensitivities(opt, LAYOUT, beta=2.0)
        for e in ranking:
            line = next(l for l in report.lines if l.startswith(e["name"] + " "))
            magnitude = abs(e["dJ_dP_K_per_W"])
            assert f"{magnitude:.4f} K" in line
            verb = "raises" if e["dJ_dP_K_per_W"] > 0 else "lowers"
            assert verb in line

    def test_convection_line_present_and_signed(self, opt, report):
        _, result = block_power_sensitivities(opt, LAYOUT, beta=2.0)
        line = next(l for l in report.lines if "convective coefficient" in l)
        assert f"{result.grad_h:+.4f} K" in line

    def test_peak_line_matches_true_peak(self, opt, report):
        _, result = block_power_sensitivities(opt, LAYOUT, beta=2.0)
        line = report.lines[1]
        assert f"{result.true_peak_k - 273.15:.2f} C" in line
