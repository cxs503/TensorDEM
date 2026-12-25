"""Tests for the formation hydrodynamic interference module and benchmark.

These tests verify the *self-consistency* of the source-only Rankine panel
method and the benchmark's REAL checks.  They do NOT assert any absolute
experimental value (that is grade WITHHELD, see the benchmark module).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "benchmarks"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from tensordem.formation_hydro_interference import (  # noqa: E402
    HullBox,
    box_panels,
    coupling_coefficient,
    induced_velocity,
    interference_case,
    solve_panels,
)


@pytest.fixture()
def hull() -> HullBox:
    return HullBox(length_m=80.0, beam_m=20.0, draught_m=4.0)


def test_hull_box_validation() -> None:
    with pytest.raises(ValueError):
        HullBox(length_m=-1.0, beam_m=20.0, draught_m=4.0)
    with pytest.raises(ValueError):
        HullBox(length_m=80.0, beam_m=20.0, draught_m=0.0)


def test_box_panels_closed_surface(hull: HullBox) -> None:
    """The wetted surface (with the image system) must be closed: the sum of
    the outward normal flux of a constant field over the panels must vanish
    (divergence theorem for a closed surface)."""
    panels = box_panels(hull)
    # For a closed surface, sum(n_i A_i) = 0 vector.
    n_sum = np.zeros(3)
    for p in panels:
        n_sum += np.array(p.normal) * p.area_m2
    # The real surface is open at the waterline; the image closes it.  The
    # z-component of the real-surface normal flux is balanced by the image,
    # so the real surface's z-flux need not vanish, but the x and y fluxes
    # must (the image mirrors x and y).
    assert abs(n_sum[0]) < 1e-9 * hull.length_m * hull.beam_m
    assert abs(n_sum[1]) < 1e-9 * hull.length_m * hull.beam_m


def test_solve_panels_bc_residual(hull: HullBox) -> None:
    """The solved source distribution must satisfy the no-penetration BC to
    within a small residual."""
    panels = box_panels(hull)
    sigma = solve_panels(panels, speed_m_s=1.0)
    u_body = (1.0, 0.0, 0.0)
    fp = [p.centre for p in panels]
    u_ind = induced_velocity(panels, sigma, fp)
    max_res = 0.0
    for i, p in enumerate(panels):
        target = (
            u_body[0] * p.normal[0]
            + u_body[1] * p.normal[1]
            + u_body[2] * p.normal[2]
        )
        induced_n = (
            u_ind[i, 0] * p.normal[0]
            + u_ind[i, 1] * p.normal[1]
            + u_ind[i, 2] * p.normal[2]
        )
        total_n = induced_n + 0.5 * sigma[i]
        denom = max(abs(target), 1e-12)
        max_res = max(max_res, abs(total_n - target) / denom)
    assert max_res < 0.05


def test_far_field_dipole_decay(hull: HullBox) -> None:
    """C_ij(d) must decay as 1/d^3 in the far field (dipole)."""
    c = coupling_coefficient(
        hull, speed_m_s=1.0, spacings_m=(1600.0, 4000.0)
    )
    r0, r1 = c["rows"]
    slope = math.log(
        abs(r1["C_ij"] / r0["C_ij"])
    ) / math.log(r1["spacing_m"] / r0["spacing_m"])
    assert -3.5 <= slope <= -2.5


def test_single_body_limit(hull: HullBox) -> None:
    """C_ij must vanish as the spacing -> infinity."""
    c = coupling_coefficient(hull, speed_m_s=1.0, spacings_m=(4000.0,))
    assert abs(c["rows"][0]["C_ij"]) < 1e-4


def test_interference_case_structure(hull: HullBox) -> None:
    c = interference_case(hull, speed_m_s=1.0, spacing_m=80.0)
    assert c["grade"] == "POTENTIAL_FLOW"
    assert c["spacing_L"] == pytest.approx(1.0)
    assert c["n_panels"] > 0
    # The interference coefficient is finite.
    assert math.isfinite(c["interference_coefficient"])


def test_speed_invariance(hull: HullBox) -> None:
    """The interference coefficient is normalised by speed, so it must be
    independent of the ship speed (potential flow is linear)."""
    c1 = interference_case(hull, speed_m_s=1.0, spacing_m=80.0)
    c2 = interference_case(hull, speed_m_s=2.0, spacing_m=80.0)
    assert c1["interference_coefficient"] == pytest.approx(
        c2["interference_coefficient"], rel=1e-9
    )


def test_benchmark_all_real_checks_pass(hull: HullBox) -> None:
    from formation_hydro_interference_benchmark import run_benchmark

    r = run_benchmark(hull, speed_m_s=1.0)
    for name in ("scaling_law", "single_body_limit", "boundary_condition"):
        assert r["checks"][name]["passed"] is True, name
    # The absolute value is honestly graded WITHHELD.
    assert r["absolute_value"]["grade"] == "WITHHELD"
    assert r["absolute_value"]["passed"] is None
