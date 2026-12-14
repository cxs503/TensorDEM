"""Regression test: DEM-THERMAL-CHAIN-CONDUCTION finite-N k_eff/k reference.

Root cause (R2, m32164)
-----------------------
The R1 spec reference for the effective-conductivity ratio was the
*infinite-N / per-sphere* limit

    k_eff/k = R_s / (R_s + R_c) = 1 / (1 + pi R / (8 a_c))

which the chain ratio approaches only as N -> inf.  For the finite
N = 20 chain the exact Dirichlet-end value is

    k_eff/k = 2N / (pi R k R_chain) = 1 / (1 + pi R (N-1) / (8 N a_c))

which is larger by the end-effect factor N/(N-1) on the constriction
share (a relative gap of ~5.05 % for N = 20, just outside the 5 %
tolerance).  The R1 value was also *inconsistent with the spec's own
finite-N R_chain reference* (R_chain = (N-1) R_c + N R_s): substituting
that R_chain into k_eff = L / (R_chain A) gives the finite-N value, not
the infinite-N limit.

This test pins the correction:
  1. the solver (ThermalChain) realises the exact finite-N value, and
  2. the spec reference in case.json is the finite-N closed form (not the
     infinite-N limit).

Before the R2 fix, check (2) failed (spec ref was the infinite-N limit);
after the fix both pass.
"""
from __future__ import annotations

import json
import math
import os

import pytest

from tensordem.thermal.contact_chain import (
    ChainCase,
    ThermalChain,
    chain_effective_conductivity,
    chain_resistance,
    contact_constriction_resistance,
    hertz_contact_radius,
    sphere_bulk_resistance,
)

_CASE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks",
    "DEM-THERMAL-CHAIN-CONDUCTION",
)
_CASE_JSON = os.path.join(_CASE_DIR, "case.json")


def _load_case() -> dict:
    with open(_CASE_JSON) as f:
        return json.load(f)


def _finite_n_ratio(R: float, N: int, a_c: float) -> float:
    """Exact finite-N Dirichlet closed form k_eff/k."""
    return 1.0 / (1.0 + math.pi * R * (N - 1) / (8.0 * N * a_c))


def _inf_n_ratio(R: float, a_c: float) -> float:
    """Infinite-N / per-sphere limit k_eff/k (the superseded R1 value)."""
    return 1.0 / (1.0 + math.pi * R / (8.0 * a_c))


@pytest.fixture(scope="module")
def case() -> dict:
    return _load_case()


@pytest.fixture(scope="module")
def params(case) -> dict:
    return case["params"]


def test_solver_realises_finite_n_exact(case, params):
    """The ThermalChain solver must realise the exact finite-N k_eff/k."""
    R = float(params["radius_m"])
    N = int(params["n_spheres"])
    F = float(params["axial_force_n"])
    nu = float(params["poisson_ratio"])
    E = float(params["elastic_modulus_pa"])
    k = float(params["solid_conductivity_w_per_mk"])
    dT = float(params["temperature_difference_k"])

    a_c = hertz_contact_radius(F, R, E, nu)
    ratio_closed = _finite_n_ratio(R, N, a_c)

    # Closed-form finite-N k_eff (independent of the solver)
    k_eff_closed = chain_effective_conductivity(N, a_c, R, k)
    assert k_eff_closed / k == pytest.approx(ratio_closed, rel=1e-12)

    # Solver: node-based 1D network, 1 cell per sphere (exact representation)
    c = ChainCase(
        n_spheres=N,
        radius=R,
        conductivity=k,
        contact_force=F,
        youngs=E,
        poisson=nu,
        t_hot=0.5 * dT,
        t_cold=-0.5 * dT,
        cells_per_sphere=1,
    )
    chain = ThermalChain(c)
    temperature = chain.solve_steady()
    k_eff_meas = chain.measured_effective_conductivity(temperature)
    ratio_meas = k_eff_meas / k

    # Solver must match the finite-N closed form to machine precision
    assert ratio_meas == pytest.approx(ratio_closed, rel=1e-9)

    # And must NOT match the infinite-N limit (guards against a regression
    # to the R1 per-sphere formula)
    ratio_inf = _inf_n_ratio(R, a_c)
    assert ratio_meas != pytest.approx(ratio_inf, rel=1e-3)


def test_spec_ref_is_finite_n_closed_form(case, params):
    """The spec k_eff/k reference must be the finite-N closed form.

    This is the check that FAILED before the R2 fix (spec ref was the
    infinite-N limit 0.038538) and PASSES after (spec ref is the finite-N
    exact value 0.040485).
    """
    R = float(params["radius_m"])
    N = int(params["n_spheres"])
    F = float(params["axial_force_n"])
    nu = float(params["poisson_ratio"])
    E = float(params["elastic_modulus_pa"])
    k = float(params["solid_conductivity_w_per_mk"])

    a_c = hertz_contact_radius(F, R, E, nu)
    ratio_finite = _finite_n_ratio(R, N, a_c)
    ratio_inf = _inf_n_ratio(R, a_c)

    # Extract the spec reference for effective_conductivity_ratio
    ref_entry = next(
        r for r in case["ref"] if r["quantity"] == "effective_conductivity_ratio"
    )
    ref_val = float(ref_entry["value"])

    # The spec ref must match the finite-N closed form (within the case
    # tolerance of 5 %, but we check tightly to pin the correction)
    assert ref_val == pytest.approx(ratio_finite, rel=1e-3), (
        f"spec k_eff/k ref {ref_val} is not the finite-N closed form "
        f"{ratio_finite:.6f}; it may be the infinite-N limit {ratio_inf:.6f}"
    )

    # And must NOT be the infinite-N limit (the R1 error)
    assert ref_val != pytest.approx(ratio_inf, rel=1e-3), (
        f"spec k_eff/k ref {ref_val} is still the infinite-N limit "
        f"{ratio_inf:.6f}; apply the R2 finite-N correction"
    )


def test_spec_internal_consistency(case, params):
    """The spec refs must be mutually consistent.

    The spec's finite-N R_chain reference, substituted into
    k_eff = L / (R_chain A), must yield the spec's k_eff/k reference.
    This is the internal-consistency check that exposed the R1 bug: the
    R1 k_eff/k ref (infinite-N limit) was inconsistent with the R1 R_chain
    ref (finite-N).
    """
    R = float(params["radius_m"])
    N = int(params["n_spheres"])
    k = float(params["solid_conductivity_w_per_mk"])

    ref_by_qty = {r["quantity"]: float(r["value"]) for r in case["ref"]}
    R_chain_ref = ref_by_qty["chain_resistance_R_chain"]
    ratio_ref = ref_by_qty["effective_conductivity_ratio"]

    # k_eff/k = L / (R_chain A) / k, with L = 2 N R, A = pi R^2
    L = 2.0 * N * R
    A = math.pi * R * R
    ratio_from_Rchain = L / (R_chain_ref * A) / k

    assert ratio_from_Rchain == pytest.approx(ratio_ref, rel=1e-3), (
        f"spec k_eff/k ref {ratio_ref} is inconsistent with the spec's own "
        f"finite-N R_chain ref {R_chain_ref}: k_eff/k from R_chain is "
        f"{ratio_from_Rchain:.6f}"
    )


def test_finite_n_vs_inf_n_gap_is_documented(params):
    """Sanity: for N=20 the finite-N vs infinite-N gap is ~5.05 %.

    Pins the magnitude of the end effect so a future change to N or the
    tolerance is conscious of the gap.
    """
    R = float(params["radius_m"])
    N = int(params["n_spheres"])
    F = float(params["axial_force_n"])
    nu = float(params["poisson_ratio"])
    E = float(params["elastic_modulus_pa"])

    a_c = hertz_contact_radius(F, R, E, nu)
    ratio_finite = _finite_n_ratio(R, N, a_c)
    ratio_inf = _inf_n_ratio(R, a_c)
    gap = abs(ratio_finite - ratio_inf) / ratio_inf
    # For N=20 the gap is ~5.05 %; allow a wide band so the test is not
    # brittle to small param changes, but pin that it is O(1/N).
    assert 0.03 < gap < 0.10, f"unexpected finite-N vs inf-N gap {gap:.4f}"
