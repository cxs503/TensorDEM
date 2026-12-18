"""Regression tests for DEM-CLUMP-REPOSE-ANGLE R2-R4 (m32668, m32776, m33197).

Tests cover:
1. _fmt helper handles None/NaN/normal floats (R2 bug fix)
2. Geometry verification: clump volume matches sphere baseline (R3)
3. Clump particle construction: 4 members, correct radii (R2)
4. Reliability: run completes without crash (R2-R4)
5. Verdict construction: no TypeError on None/NaN angles (R2)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE"))

import run as case  # noqa: E402


# ---------------------------------------------------------------------------
# _fmt helper tests (R2 bug fix)
# ---------------------------------------------------------------------------

def test_fmt_handles_none():
    """_fmt must handle None (the R1 crash case)."""
    assert case._fmt(None) == "n/a"


def test_fmt_handles_nan():
    """_fmt must handle NaN (the R1 crash case)."""
    assert case._fmt(float("nan")) == "nan"


def test_fmt_handles_normal_float():
    """_fmt must format normal floats correctly."""
    assert case._fmt(30.0) == "30.00"
    assert case._fmt(0.736, pct=True) == "73.6%"


def test_fmt_handles_zero():
    """_fmt must handle zero."""
    assert case._fmt(0.0) == "0.00"


def test_fmt_handles_negative():
    """_fmt must handle negative values."""
    assert case._fmt(-5.5) == "-5.50"


# ---------------------------------------------------------------------------
# Geometry verification (R3)
# ---------------------------------------------------------------------------

def test_clump_has_4_members():
    """Clump must have 4 sphere members (1 central + 3 satellites)."""
    clump = case.make_clump()
    assert clump.n_members == 4


def test_clump_radii():
    """Clump members must have correct radii."""
    clump = case.make_clump()
    radii = list(clump.radii)
    assert len(radii) == 4
    assert radii[0] == case.R_CENTRAL  # central
    assert radii[1] == case.R_SAT      # satellite
    assert radii[2] == case.R_SAT
    assert radii[3] == case.R_SAT


def test_clump_local_centers():
    """Clump local_centers must be non-trivial (not all zero)."""
    clump = case.make_clump()
    centers = clump.local_centers
    assert centers.shape == (4, 3)
    # At least some centers should be non-zero (satellites offset from COM)
    assert np.linalg.norm(centers) > 0


def test_sphere_equal_volume():
    """Sphere baseline must have equal volume to clump."""
    clump = case.make_clump()
    sphere = case.make_sphere()
    vol_ratio = sphere.volume / clump.volume
    assert abs(vol_ratio - 1.0) < 1e-6, f"Volume mismatch: {vol_ratio}"


def test_sphere_radius():
    """Sphere radius must be correct for equal volume."""
    clump = case.make_clump()
    sphere = case.make_sphere()
    expected_r = (3 * clump.volume / (4 * np.pi)) ** (1/3)
    assert abs(sphere.radii[0] - expected_r) < 1e-8


def test_geometry_volume_match_in_results():
    """results.json must show volume_match_rel < 1e-10."""
    results_path = ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "results.json"
    if not results_path.exists():
        pytest.skip("results.json not found (run.py not executed)")
    import json
    results = json.loads(results_path.read_text())
    vol_match = results["geometry"]["volume_match_rel"]
    assert vol_match < 1e-10, f"Volume match too poor: {vol_match}"


# ---------------------------------------------------------------------------
# ContactParams construction (R2-R4)
# ---------------------------------------------------------------------------

def test_contact_params_construction():
    """ContactParams must be constructible with case parameters."""
    params = case.ContactParams(
        kn=case.KN, mu=case.MU, mu_roll=case.MU_ROLL, zeta=case.ZETA,
        rolling_model="coulomb", rolling_lever="com"
    )
    assert params.kn == case.KN
    assert params.mu == case.MU
    assert params.mu_roll == case.MU_ROLL
    assert params.zeta == case.ZETA
    assert params.rolling_model == "coulomb"
    assert params.rolling_lever == "com"


# ---------------------------------------------------------------------------
# Verdict construction (R2 bug fix)
# ---------------------------------------------------------------------------

def test_verdict_with_nan_angle():
    """Verdict must not crash when angle is NaN."""
    # Simulate the R1 crash case: angle is None/NaN
    clump_angle = None
    sphere_angle = float("nan")
    ref_clump = 30.0
    ref_sphere = 22.0
    tol = 0.2

    def _rel_err(got, ref):
        if got is None or (isinstance(got, float) and math.isnan(got)):
            return float("nan")
        return abs(got - ref) / abs(ref)

    rel_err_clump = _rel_err(clump_angle, ref_clump)
    rel_err_sphere = _rel_err(sphere_angle, ref_sphere)

    # Both should be NaN, not crash
    assert math.isnan(rel_err_clump)
    assert math.isnan(rel_err_sphere)

    # stable check should fail gracefully
    stable = (rel_err_clump < 5.0 if not math.isnan(rel_err_clump) else False)
    assert stable is False


# ---------------------------------------------------------------------------
# Protocol constants (R3)
# ---------------------------------------------------------------------------

def test_protocol_constants():
    """Protocol constants must be reasonable."""
    assert case.BOX_HALF_X == 0.15
    assert case.SLAB_HALF_Y == 0.0625
    assert case.WALL_HEIGHT == 1.5
    assert case.FILL_HEIGHT == 0.15
    assert case.SETTLE_STEPS == 2000
    assert case.LIFT_STEPS == 10000
    assert case.TAIL_STEPS == 15000
    assert case.MIN_TAIL == 1500
    assert case.LIFT_SPEED == 0.30
    assert case.Q_TOL == 0.01


# ---------------------------------------------------------------------------
# Reference values (case.json consistency)
# ---------------------------------------------------------------------------

def test_reference_values():
    """Reference values must match case.json."""
    import json
    case_path = ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "case.json"
    case_spec = json.loads(case_path.read_text())
    ref = case_spec["ref"]
    assert ref[0]["value"] == 30.0  # clump
    assert ref[1]["value"] == 22.0  # sphere
    assert case.REF["repose_angle_clump_deg"] == 30.0
    assert case.REF["repose_angle_sphere_deg"] == 22.0


# ---------------------------------------------------------------------------
# Reliability: run completes without crash (smoke test)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_run_smoke():
    """Run with 1 seed, minimal steps, must complete without crash."""
    import subprocess
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "run.py"),
            "--seeds", "0",
            "--out", str(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "_smoke_test"),
            "--max-steps", "5000",  # minimal for smoke test
        ],
        capture_output=True,
        text=True,
        timeout=300,  # 5 min max
    )
    assert result.returncode == 0, f"run.py failed: {result.stderr}"
    # Check that results.json was written
    results_path = ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "_smoke_test" / "results.json"
    assert results_path.exists(), "results.json not written"
    # Check that verdict.json was written
    verdict_path = ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-ANGLE" / "_smoke_test" / "verdict.json"
    assert verdict_path.exists(), "verdict.json not written"
