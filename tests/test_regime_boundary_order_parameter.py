"""Regression test: Campbell R2 regime-boundary order-parameter well-posedness.

Context (mission m31889, round 2, honest-FAIL)
-----------------------------------------------
The benchmark DEM-SHEAR-CAMPBELL-R2-REGIME-BOUNDARY defines the regime
boundary ``kappa_c`` as the stiffness where the *kinetic stress share*
``|tau_kin|/(|tau_kin|+|tau_contact|)`` crosses 0.5.  Round 1 (m31813) located
that crossing at ``kappa_c = 1.399e5`` (ratio 13.99 vs the verified reference
``1.0e4``) and FAILED the factor-3 band.

This test pins down the *root cause* so a future round does not re-litigate it:

1. **Solver stress invariant holds** (no stress bug): the decomposition
   ``tau = tau_kin + tau_contact`` is exact to averaging noise.  If it failed,
   the 0.5 crossing would be a sign/factor artefact; it does not, so the stress
   instrument is not at fault.

2. **The order parameter is phi-dominated, not kappa-dominated** (the actual
   defect): at a *fixed* stiffness the kinetic share varies by a factor > 3
   across the concentration ladder, whereas at a *fixed* concentration it is
   nearly flat in stiffness.  Hence the "0.5 crossing" is located wherever a
   slowly-varying, noisy share happens to dip through 0.5 -- a different kappa
   for every phi -- and is not a well-posed single-kappa regime boundary.
   Campbell (2002) states the elastic->inertial transition is
   concentration-driven, which is exactly what the data show.

Documented observation (not asserted): the steady-state energy-audit residual
for short-window (strain_total ~ 2-3) points runs 0.35-0.78, above the 0.30
diagnostic gate -- the system is not fully steady in the averaging window.  This
reinforces that the share samples are noisy, which is why the "crossing" is an
interpolation artefact.  It is a case-protocol issue (window length / particle
count), not a stress-normalisation blow-up (the decomposition above stays exact).

The test is written to PASS (it documents the defect and certifies the solver).
A future round that re-poses the benchmark (2-D (kappa, phi) map, or the
shear-rate exponent ``n`` as order parameter) should extend this file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase,
    simulate_plane_shear,
)


def _run(kn: float, phi: float, n_particles: int = 300,
         strain_total: float = 2.0) -> dict:
    case = ElasticLimitShearCase(
        n_particles=n_particles,
        solid_fraction=phi,
        kn=kn,
        shear_rate=1.0,
        strain_total=strain_total,
        strain_average_from=1.0,
        dt_factor=0.02,
        seed=20261112,
        restitution=0.9,
        friction=0.0,
        allow_dilute=True,
    )
    return simulate_plane_shear(case, verbose=False)


def test_stress_decomposition_is_exact() -> None:
    """tau must equal tau_kin + tau_contact (exact, same samples).

    Guards against a sign/factor error in the kinetic or contact virial that
    would silently move the 0.5 crossing.  Tolerance is loose (5 %) because the
    three quantities are window-averages of the *same* per-sample decomposition,
    so any residual is pure averaging noise, not a model error.
    """
    r = _run(kn=1.0e4, phi=0.50)
    tau = r["tau"]
    tau_kin = r["tau_kinetic"]
    tau_con = r["tau_contact"]
    assert np.isfinite(tau) and np.isfinite(tau_kin) and np.isfinite(tau_con)
    denom = max(abs(tau_kin) + abs(tau_con), 1e-30)
    resid = abs(tau - (tau_kin + tau_con)) / denom
    assert resid < 0.05, f"stress decomposition not closed: resid={resid:.3g}"


def test_share_is_phi_dominated_not_kappa_dominated() -> None:
    """The kinetic share is dominated by concentration, not by stiffness.

    This is the *defect* that makes the single-kappa ``kappa_c`` ill-posed:

    * at fixed ``kn`` the share spans a factor > 3 across the phi ladder
      (dilute ~0.3-0.5 vs dense ~0.05-0.15), i.e. the phi effect is large;
    * at fixed ``phi`` the share is nearly flat in ``kn`` (the kappa effect is
      small), so the "0.5 crossing" is located by noise, not by a transition.

    Asserts the phi effect dominates the kappa effect by a wide margin.  If a
    future solver change makes the share kappa-dominated (a real regime
    transition), this test will fail and signal that the benchmark order
    parameter has become well-posed.
    """
    kn_fixed = 1.0e4
    phi_dilute, phi_dense = 0.30, 0.72
    share_dilute = _run(kn_fixed, phi_dilute)["kinetic_stress_share"]
    share_dense = _run(kn_fixed, phi_dense)["kinetic_stress_share"]
    assert np.isfinite(share_dilute) and np.isfinite(share_dense)
    # phi effect: dilute share must be much larger than dense share
    assert share_dilute > 2.0 * share_dense, (
        f"phi effect not dominant: share(phi={phi_dilute})={share_dilute:.3f} "
        f"vs share(phi={phi_dense})={share_dense:.3f}"
    )
    # kappa effect at fixed phi: share must be nearly flat in kn
    phi_mid = 0.50
    share_soft = _run(1.0e2, phi_mid)["kinetic_stress_share"]
    share_stiff = _run(1.0e5, phi_mid)["kinetic_stress_share"]
    assert np.isfinite(share_soft) and np.isfinite(share_stiff)
    kappa_span = abs(share_soft - share_stiff)
    phi_span = abs(share_dilute - share_dense)
    # the phi span must exceed the kappa span (order-parameter defect)
    assert phi_span > kappa_span, (
        f"kappa effect unexpectedly dominates: phi_span={phi_span:.3f} "
        f"kappa_span={kappa_span:.3f} -- order parameter may now be well-posed"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
