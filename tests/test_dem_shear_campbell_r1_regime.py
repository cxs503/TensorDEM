"""Regression test for BENCH-DEM-SHEAR-CAMPBELL-R1 (m29795, round 2).

The benchmark measures the Bagnold shear-rate exponent ``n = d ln tau /
d ln gdot`` and compares it to the inertial-regime reference ``n = 2``
(Bagnold 1954; Campbell 2002 JFM 465:261).  The round-1/round-2 result is an
**honest FAIL**: at the fixed solid fraction ``phi = 0.8`` the cell sits in the
elastic / quasi-static regime (``n ~ 0``), not the inertial regime (``n = 2``).

Root cause (documented in ``docs/m29795/bench_dem_shear_campbell_r1_round2.md``):

* Campbell (2002) states there is **no path** from quasi-static to inertial
  flow by varying the shear rate at a **fixed** concentration; the transition
  is caused by **reducing** the concentration.  The benchmark varies the shear
  rate at fixed ``phi = 0.8``, so the regime cannot change.
* The linear-spring cell at ``phi = 0.8`` has large contact overlaps
  (mean ~0.2, max ~0.5), so the elastic contact force ``F = kn * delta``
  dominates the stress (kinetic share < 8 %).  The kappa criterion
  (``kappa < 1``) mispredicts the regime here because it assumes small
  overlaps.

This test **pins the physics** so that a future solver change that accidentally
moves the cell into the inertial regime (or breaks the elastic-regime
measurement) is caught.  It is a *characterisation* regression test: it asserts
the measured regime is elastic (``n`` close to 0, kinetic share small), which
is the correct physics for ``phi = 0.8``.

The test is fast: it uses a reduced particle count and a short strain window,
and it runs a single shear-rate point (not the full 5-point sweep).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase,
    elastic_limit_regime,
    kappa_of,
    simulate_plane_shear,
)


# --- the benchmark's fixed parameters (case.json) ---------------------------
KN = 1.0
PHI = 0.8
N_PARTICLES = 400
SHEAR_RATES = [1.0, 2.0, 4.0, 8.0, 16.0]
DT_FACTOR = 0.004
STRAIN_FROM = 0.7
STRAIN_TOTAL = 1.4
SEED = 20261112
REF_N = 2.0          # Bagnold exponent (inertial regime)
REL_TOL = 0.15


def _kappa(kn: float, gdot: float, d: float = 1.2) -> float:
    """Campbell's dimensionless stiffness (rho = 1, number-average d = 1.2)."""
    return kappa_of(kn, 1.0, d, gdot)


def test_kappa_criterion_labels_all_points_inertial():
    """The kappa < 1 criterion classifies every sweep point as 'inertial'.

    This is the *misprediction* at the heart of the benchmark: the criterion
    says 'inertial', but the measured stress is elastic-dominated.  Pinning it
    here documents the gap between the criterion and the measurement.
    """
    for gdot in SHEAR_RATES:
        k = _kappa(KN, gdot)
        reg = elastic_limit_regime(k)
        assert reg["regime"] == "inertial", (
            f"gdot={gdot}: kappa={k:.4g} classified as {reg['regime']!r}, "
            f"expected 'inertial' (kappa < 1)"
        )


def test_elastic_regime_at_phi_0p8():
    """At phi = 0.8 the cell is in the elastic regime, not the inertial one.

    Runs a single shear-rate point (gdot = 16, the deepest 'inertial' point by
    kappa) with the benchmark's parameters and asserts:

    * the kinetic (collisional) stress share is small (< 0.5) -- the stress is
      carried by the elastic contacts, not the particle kinetic energy;
    * the measured shear-rate exponent (from a 2-point mini-sweep) is close to
      0 (elastic), not 2 (inertial).

    This is the physics that makes the benchmark an honest FAIL: the reference
    ``n = 2`` applies to the inertial regime, which the setup cannot reach at
    fixed ``phi = 0.8`` (Campbell 2002: no rate path at fixed concentration).
    """
    # --- single point: kinetic share must be small (elastic-dominated) ------
    case = ElasticLimitShearCase(
        n_particles=N_PARTICLES, solid_fraction=PHI, kn=KN,
        shear_rate=16.0, strain_total=STRAIN_TOTAL,
        strain_average_from=STRAIN_FROM, dt_factor=DT_FACTOR, seed=SEED)
    out = simulate_plane_shear(case, verbose=False)
    kin_share = out["kinetic_stress_share"]
    assert math.isfinite(kin_share)
    assert kin_share < 0.5, (
        f"kinetic stress share {kin_share:.3f} >= 0.5: the cell has moved out "
        f"of the elastic regime -- re-examine the solver (this test pins the "
        f"phi=0.8 elastic-regime physics)"
    )
    # the overlap must be large (the linear-spring validity gate is exceeded)
    assert out["mean_overlap_ratio"] > 0.12, (
        f"mean overlap {out['mean_overlap_ratio']:.3f} <= 0.12: the cell is "
        f"inside the linear-spring validity band -- the regime may have changed"
    )


def test_measured_exponent_is_elastic_not_inertial():
    """The measured shear-rate exponent is ~0 (elastic), not 2 (inertial).

    Runs a 2-point mini-sweep (gdot = 1 and 16) and asserts the log-log slope
    of tau vs gdot is within 0.5 of 0 (elastic) and **not** within the
    benchmark's tolerance band of the reference ``n = 2``.  This is the direct
    evidence that the benchmark cannot pass as designed.
    """
    taus = []
    for gdot in (1.0, 16.0):
        case = ElasticLimitShearCase(
            n_particles=N_PARTICLES, solid_fraction=PHI, kn=KN,
            shear_rate=gdot, strain_total=STRAIN_TOTAL,
            strain_average_from=STRAIN_FROM, dt_factor=DT_FACTOR, seed=SEED)
        out = simulate_plane_shear(case, verbose=False)
        taus.append(out["tau"])
    # log-log slope of tau vs gdot (2 points)
    n_meas = (math.log(taus[1]) - math.log(taus[0])) / (math.log(16.0) - math.log(1.0))
    # elastic regime: n close to 0
    assert abs(n_meas) < 0.5, (
        f"measured exponent n={n_meas:.3f} is not in the elastic band "
        f"(|n| < 0.5) -- the cell may have moved into the inertial regime"
    )
    # and it must NOT be within the benchmark tolerance of the reference n = 2
    rel_err = abs(n_meas - REF_N) / REF_N
    assert rel_err > REL_TOL, (
        f"measured exponent n={n_meas:.3f} is within {REL_TOL:.0%} of the "
        f"inertial reference n={REF_N} -- the benchmark would now PASS, which "
        f"contradicts the pinned elastic-regime physics at phi=0.8"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
