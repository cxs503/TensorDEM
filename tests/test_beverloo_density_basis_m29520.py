"""m29520 -- the Beverloo comparison must sit on a *consistent* density basis.

Regression for the m15418 audit defect: ``beverloo_prediction`` evaluated the
correlation at a hard-coded ``phi = 0.64`` while the simulated bed packs at a
lower fraction.  Beverloo's ``W`` is *linear* in the in-situ bulk density, so a
mismatched density basis understates the deviation (a filed "-14.9% PASS" that
is "+33.7% FAIL" on the consistent basis).

These tests pin the fix without running a full DEM discharge:

* ``beverloo_prediction(rho_b=...)`` uses the supplied (measured) density and
  labels the basis ``"measured"``;
* ``beverloo_prediction()`` with no ``rho_b`` and no ``packing_fraction`` keeps
  the legacy ``phi = 0.64`` basis (backward compatible, labelled);
* ``beverloo_prediction(packing_fraction=...)`` uses that fraction;
* the linear-in-rho_b property holds (doubling rho_b doubles W);
* ``recovered_C`` inverts the consistent-basis prediction exactly.
"""
from __future__ import annotations

import math

import pytest

from tensordem.beverloo_discharge import (
    BeverlooCase,
    beverloo_prediction,
    recovered_C,
)

# a fixed in-regime geometry (D/d = 5, silo_D/D = 2.6, bed/D = 4.0)
CASE = dict(radius=0.010, density=2500.0, silo_radius=0.130, fill_height=0.40,
            orifice_diameter=0.100, gravity=9.81)
C_LIT = 0.58
K_LIT = 1.4


def _case(**kw) -> BeverlooCase:
    return BeverlooCase(**{**CASE, **kw})


def test_explicit_rho_b_is_used_and_labelled():
    case = _case()
    rho_measured = 1018.0  # a realistic settled-bed bulk density
    pred = beverloo_prediction(case, C=C_LIT, k=K_LIT, rho_b=rho_measured)
    assert pred["rho_b"] == pytest.approx(rho_measured)
    assert pred["rho_b_basis"] == "measured"
    # hand-computed reference on the same basis
    d = 2.0 * case.radius
    D_eff = case.orifice_diameter - K_LIT * d
    expect = C_LIT * rho_measured * math.sqrt(case.gravity) * D_eff ** 2.5
    assert pred["W_kg_s"] == pytest.approx(expect, rel=1e-12)


def test_no_rho_b_defaults_to_legacy_phi_064():
    case = _case()
    pred = beverloo_prediction(case, C=C_LIT, k=K_LIT)
    assert pred["rho_b"] == pytest.approx(0.64 * case.density)
    assert pred["rho_b_basis"] == "legacy_phi_0.64"


def test_packing_fraction_basis():
    case = _case(packing_fraction=0.41)
    pred = beverloo_prediction(case, C=C_LIT, k=K_LIT)
    assert pred["rho_b"] == pytest.approx(0.41 * case.density)
    assert pred["rho_b_basis"] == "case_packing_fraction"


def test_W_is_linear_in_rho_b():
    """The m15418 defect is only visible because W is linear in rho_b."""
    case = _case()
    w1 = beverloo_prediction(case, C=C_LIT, k=K_LIT, rho_b=1000.0)["W_kg_s"]
    w2 = beverloo_prediction(case, C=C_LIT, k=K_LIT, rho_b=2000.0)["W_kg_s"]
    assert w2 == pytest.approx(2.0 * w1, rel=1e-12)
    assert w1 > 0.0


def test_density_basis_shifts_the_prediction_by_the_density_ratio():
    """A bed at phi=0.41 vs the legacy phi=0.64 shifts W by 0.41/0.64.

    This is exactly the factor the m15418 audit found (x1.57 understatement).
    """
    case = _case()
    w_meas = beverloo_prediction(case, C=C_LIT, k=K_LIT,
                                 rho_b=0.41 * case.density)["W_kg_s"]
    w_leg = beverloo_prediction(case, C=C_LIT, k=K_LIT)["W_kg_s"]
    assert w_leg / w_meas == pytest.approx(0.64 / 0.41, rel=1e-12)


def test_recovered_C_inverts_consistent_basis():
    case = _case()
    rho_measured = 1018.0
    pred = beverloo_prediction(case, C=C_LIT, k=K_LIT, rho_b=rho_measured)
    c_back = recovered_C(case, pred["W_kg_s"], k=K_LIT, rho_b=rho_measured)
    assert c_back == pytest.approx(C_LIT, rel=1e-12)


def test_invalid_orifice_gives_zero_and_invalid_flag():
    # a *valid* case (D/d = 3.5 >= 3) but a large k so D - k*d <= 0 -> W = 0
    case = _case(radius=0.01, orifice_diameter=0.07)  # D/d = 3.5 (valid)
    pred = beverloo_prediction(case, C=C_LIT, k=4.0, rho_b=1000.0)
    assert pred["W_kg_s"] == 0.0
    assert pred["valid"] is False
    assert pred["rho_b_basis"] == "measured"


def test_packing_fraction_validated():
    with pytest.raises(Exception):
        _case(packing_fraction=1.5)  # > 1
    with pytest.raises(Exception):
        _case(packing_fraction=0.0)  # <= 0
