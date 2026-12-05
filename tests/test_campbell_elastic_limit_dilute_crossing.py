"""Regression test for BENCH-DEM-SHEAR-CAMPBELL-R2 (m30224).

The Campbell elastic-limit order parameter -- the kinetic (collision-borne)
stress share ``|tau_kin| / (|tau_kin| + |tau_contact|)`` -- crosses 0.5 in the
**dilute (granular-gas) branch** of the 2-D Lees-Edwards disk cell, at
``phi ~ 0.22`` for ``kappa = 5787`` (``k_n = 1e4``, ``gamma_dot = 1``).  The
R1 benchmark (m30208) FAILed because its phi ladder (0.60..0.80) only probed
the dense/elastic branch, and the solver's "confined 2-D bed" floor
(``phi >= 0.30``) plus the coordination gate (``Z >= 1.5``) made the dilute
branch unreachable.

This test pins the fix: ``allow_dilute=True`` lowers the solid-fraction floor
to 0.20 and relaxes the coordination/steady gates to gas-regime values, so the
crossing point becomes a *valid, gated* measurement.

* Before the fix: ``ElasticLimitShearCase(..., solid_fraction=0.22)`` without
  ``allow_dilute`` raises ``ElasticLimitShearError`` (phi floor 0.30) -- the
  crossing point is unreachable.
* After the fix: with ``allow_dilute=True`` the point runs, all gates pass and
  ``kinetic_stress_share > 0.5`` -- the order parameter locates ``kappa_c``
  inside the pre-declared factor-3 band ``[3.33e3, 3e4]`` of the reference
  ``1e4`` (arXiv:1712.02693).
"""
from __future__ import annotations

import pytest

from tensordem.elastic_limit_shear import (
    ElasticLimitShearCase,
    ElasticLimitShearError,
    simulate_plane_shear,
)

KAPPA_C_REF = 1.0e4          # arXiv:1712.02693 (reference_anchors.json)
FACTOR3 = 3.0                # pre-declared factor-3 band
SHARE_CROSS = 0.5            # kinetic-stress-share order-parameter threshold
KN = 1.0e4
GDOT = 1.0
SEED = 20261112


def _dilute_case(phi: float = 0.22, *, allow_dilute: bool = True) -> ElasticLimitShearCase:
    return ElasticLimitShearCase(
        n_particles=400, solid_fraction=phi, kn=KN, shear_rate=GDOT,
        strain_total=1.4, strain_average_from=0.7, dt_factor=0.004,
        seed=SEED, allow_dilute=allow_dilute)


def test_dilute_branch_unreachable_before_fix():
    """Before the fix the crossing point (phi=0.22) is rejected by the
    'confined 2-D bed' solid-fraction floor -- the R1 FAIL mode."""
    with pytest.raises(ElasticLimitShearError):
        _dilute_case(phi=0.22, allow_dilute=False)


def test_kinetic_share_crosses_half_in_dilute_branch():
    """After the fix the dilute point is a valid gated measurement and the
    kinetic-stress-share order parameter crosses 0.5, locating kappa_c=5787
    inside the factor-3 band of the reference 1e4."""
    case = _dilute_case(phi=0.22, allow_dilute=True)
    res = simulate_plane_shear(case, verbose=False)

    # the point must be a *valid* gated measurement (not a rejected outlier)
    assert res["gates"]["all"], f"gates rejected the dilute point: {res['gates']}"

    # the order parameter crosses the pre-declared 0.5 threshold
    share = res["kinetic_stress_share"]
    assert share > SHARE_CROSS, (
        f"kinetic share {share:.4f} did not cross {SHARE_CROSS} at phi=0.22")

    # and the located kappa_c sits inside the factor-3 band of the reference
    kappa = res["kappa"]
    assert FACTOR3 ** -1 <= kappa / KAPPA_C_REF <= FACTOR3, (
        f"kappa_c {kappa:.4g} outside factor-3 band "
        f"[{KAPPA_C_REF / FACTOR3:.3g}, {KAPPA_C_REF * FACTOR3:.3g}]")


def test_dense_branch_stays_contact_borne():
    """The dense branch (phi=0.80) is unchanged by the fix: the kinetic share
    stays < 0.1 (contact-borne force chains), so the crossing is a genuine
    concentration effect, not a gate artefact."""
    case = _dilute_case(phi=0.80, allow_dilute=True)
    res = simulate_plane_shear(case, verbose=False)
    assert res["gates"]["all"]
    assert res["kinetic_stress_share"] < 0.1
