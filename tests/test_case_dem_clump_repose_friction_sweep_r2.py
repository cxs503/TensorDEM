"""Regression tests for DEM-CLUMP-REPOSE-FRICTION-SWEEP R2 (m35569).

Root cause (R1 FAIL): the lifted-box lift was too small.  With
``LIFT_STEPS=10000`` at ``LIFT_SPEED=0.30 m/s`` and ``DT=1e-5 s`` the walls
only rose ``10000 * 0.30 * 1e-5 = 0.03 m``, but the fill is ``0.15 m`` tall.
So the walls never cleared the fill; only the bottom 3 cm of the bed could
flow out, and the rest of the bed stayed confined and compacted into a
1-2 particle thick flat layer (peak height 0.022-0.037 m, max radius up to
the 0.20 m floor edge).  A flat layer has no well-defined flank, so the
measured "repose angle" was a degenerate statistic (1.9-14 deg, non-
monotone in mu_p) that could never reach the Ai et al. 2011 clump band
(25-35 deg).

Fix (R2): raise ``LIFT_STEPS`` so the walls clear the full fill height
before the quiescence-gated tail, letting the bed flow out and form a
proper ridge/cone whose flank angle is a meaningful measure of the
material's angle of repose.

The regression guard below fails on the R1 protocol (lift 0.03 m < fill
0.15 m) and passes on the R2 protocol (lift >= fill).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "DEM-CLUMP-REPOSE-FRICTION-SWEEP"))

import run as case  # noqa: E402


# ---------------------------------------------------------------------------
# Root-cause guard: the lift must clear the fill
# ---------------------------------------------------------------------------

def test_lift_clears_fill():
    """The lifted-box lift height must be >= the fill height.

    If the walls do not clear the fill, only the bottom slice of the bed can
    flow out and the rest stays confined, compacting into a flat layer with
    no well-defined flank (the R1 defect).  This is the regression guard for
    the m35569 R2 fix.
    """
    lift_height = case.LIFT_STEPS * case.LIFT_SPEED * case.DT
    assert lift_height >= case.FILL_HEIGHT, (
        f"lift height {lift_height:.4f} m < fill height {case.FILL_HEIGHT:.4f} m: "
        "walls do not clear the fill, the bed spreads into a flat layer "
        "(R1 defect). Raise LIFT_STEPS so LIFT_STEPS*LIFT_SPEED*DT >= FILL_HEIGHT."
    )


def test_lift_margin():
    """The lift should clear the fill with a small margin (>= 10%) so the
    topmost particles are not still touching the wall lip when the tail
    starts (which would keep the bed confined and flat)."""
    lift_height = case.LIFT_STEPS * case.LIFT_SPEED * case.DT
    margin = lift_height - case.FILL_HEIGHT
    assert margin >= 0.10 * case.FILL_HEIGHT, (
        f"lift margin {margin:.4f} m < 10% of fill height "
        f"{0.10 * case.FILL_HEIGHT:.4f} m: the wall lip may still confine the "
        "top of the bed at the start of the tail."
    )


# ---------------------------------------------------------------------------
# Protocol constants (spec consistency)
# ---------------------------------------------------------------------------

def test_protocol_constants_spec():
    """The spec-fixed protocol constants must be unchanged (R2 only changes
    the lift, not the box/fill/settle)."""
    assert case.BOX_HALF_X == 0.15
    assert case.SLAB_HALF_Y == 0.0625
    assert case.WALL_HEIGHT == 1.5
    assert case.FILL_HEIGHT == 0.15
    assert case.SETTLE_STEPS == 2000
    assert case.LIFT_SPEED == 0.30
    assert case.Q_TOL == 0.01
    assert case.DT == 1.0e-5
    assert case.KN == 1.0e6
    assert case.MU_ROLL == 0.0
    assert case.MU_FLOOR == 0.5
    assert case.SEED == 20261224


def test_mu_p_sweep_spec():
    """The mu_p sweep must be the spec sweep [0.2, 0.4, 0.6, 0.8]."""
    assert case.MU_P_SWEEP == [0.2, 0.4, 0.6, 0.8]


# ---------------------------------------------------------------------------
# Particle geometry (unchanged from R1)
# ---------------------------------------------------------------------------

def test_clump_has_4_members():
    clump = case.make_clump()
    assert clump.n_members == 4


def test_clump_radii():
    clump = case.make_clump()
    radii = list(clump.radii)
    assert radii[0] == case.R_CENTRAL
    assert radii[1] == case.R_SAT
    assert radii[2] == case.R_SAT
    assert radii[3] == case.R_SAT


def test_sphere_equal_volume():
    clump = case.make_clump()
    sphere = case.make_sphere()
    vol_ratio = sphere.volume / clump.volume
    assert abs(vol_ratio - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Verdict construction (no crash on None/NaN angles)
# ---------------------------------------------------------------------------

def test_verdict_no_crash_on_none_angle():
    """build_verdict must not crash when all angles are None (degenerate
    flat-layer case)."""
    results = {
        "runs": {
            "clump": {
                f"mu_p{mu}": {
                    "mu_p": mu,
                    "angle_deg": None,
                    "quiesced": True,
                    "tail_steps_used": 40000,
                    "tail_mean_speed_m_s": 0.009,
                    "n_below_floor": 0,
                    "measurement": {
                        "angle_hull_deg": None,
                        "hull_consistency_deg": float("nan"),
                    },
                }
                for mu in case.MU_P_SWEEP
            },
            "sphere": {},
        }
    }
    v = case.build_verdict(results)
    assert v["verdict"] in ("PASS", "FAIL")
    assert v["got"]["in_reachability_window"] is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
