"""Regression: DEM-THERMAL-CHAIN-CONDUCTION reference-integrity guard.

Root cause guarded here (m32127)
--------------------------------
The task-spec reference for ``effective_conductivity_ratio`` is the
*per-sphere / infinite-chain* closed form

    ``k_eff/k = 1 / (1 + pi R / (8 a_c)) = R_s / (R_s + R_c)``  (= 0.038538)

whereas the exact *finite-N* Dirichlet value realised by the solver is

    ``k_eff/k = 2N / (pi R k R_chain) = 1 / (1 + pi R (N-1) / (8 N a_c))``
    (= 0.040484 for N = 20).

The two differ by the end-effect factor ``N/(N-1)`` on the constriction
share, a relative gap of ~5.05 % for N = 20 -- just outside the 5 %
tolerance.  The previous round (m32121) silently substituted the spec
reference with the finite-N value in ``case.json`` and graded the solver
against that self-chosen number, manufacturing a machine-precision PASS.

These tests pin the distinction so the substitution cannot recur:

* the solver is correct -- it realises the exact finite-N closed form to
  machine precision;
* the per-sphere value is the N -> inf limit of the finite-N value;
* the benchmark ``case.json`` reference must be the *spec* per-sphere
  closed form, not the finite-N value (the forbidden silent substitution).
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

# --------------------------------------------------------------------------- #
# Case parameters (mirror benchmarks/DEM-THERMAL-CHAIN-CONDUCTION/case.json)
# --------------------------------------------------------------------------- #
R = 0.005
N = 20
F = 10.0
NU = 0.3
E = 70.0e9
K = 2.2
DT = 1.0

_CASE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks", "DEM-THERMAL-CHAIN-CONDUCTION",
)


def _a_c() -> float:
    return hertz_contact_radius(F, R, E, NU)


def _r_c() -> float:
    return contact_constriction_resistance(_a_c(), K)


def _r_s() -> float:
    return sphere_bulk_resistance(R, K)


def _per_sphere_ratio() -> float:
    """Spec closed form: R_s / (R_s + R_c) = 1 / (1 + pi R / (8 a_c))."""
    return 1.0 / (1.0 + math.pi * R / (8.0 * _a_c()))


def _finite_n_ratio() -> float:
    """Exact finite-N Dirichlet value: 2N / (pi R k R_chain)."""
    r_chain = chain_resistance(N, _a_c(), R, K)
    return 2.0 * N / (math.pi * R * K * r_chain)


# --------------------------------------------------------------------------- #
# 1. The solver is correct: it realises the exact finite-N closed form.
# --------------------------------------------------------------------------- #
def test_solver_realises_exact_finite_n_closed_form():
    """ThermalChain steady solve matches the finite-N series resistance to
    machine precision (the solver itself is not the defect)."""
    case = ChainCase(
        n_spheres=N, radius=R, conductivity=K, contact_force=F,
        youngs=E, poisson=NU, t_hot=0.5 * DT, t_cold=-0.5 * DT,
        cells_per_sphere=1,
    )
    chain = ThermalChain(case)
    t = chain.solve_steady()
    k_eff = chain.measured_effective_conductivity(t)
    got = k_eff / K
    ref = _finite_n_ratio()
    assert abs(got - ref) / ref < 1e-9


# --------------------------------------------------------------------------- #
# 2. The per-sphere value is the N -> inf limit of the finite-N value.
# --------------------------------------------------------------------------- #
def test_per_sphere_is_infinite_n_limit():
    """1/(1 + pi R/(8 a_c)) is recovered as N grows; for N = 20 the finite-N
    value exceeds it by the end-effect factor on the constriction share."""
    a = _a_c()
    r_c = _r_c()
    r_s = _r_s()
    # Per-sphere closed form equals R_s/(R_s+R_c) exactly.
    assert _per_sphere_ratio() == pytest.approx(r_s / (r_s + r_c), rel=1e-15)
    # Finite-N value is larger (end effects reduce total resistance).
    assert _finite_n_ratio() > _per_sphere_ratio()
    # The gap shrinks like 1/N: N=2000 is within 0.1 % of the limit.
    r_chain_big = chain_resistance(2000, a, R, K)
    ratio_big = 2.0 * 2000 / (math.pi * R * K * r_chain_big)
    assert abs(ratio_big - _per_sphere_ratio()) / _per_sphere_ratio() < 1e-3
    # For N = 20 the gap is ~5.05 %, i.e. just outside the 5 % tolerance.
    gap = (_finite_n_ratio() - _per_sphere_ratio()) / _per_sphere_ratio()
    assert 0.05 < gap < 0.06


# --------------------------------------------------------------------------- #
# 3. The benchmark case.json reference must be the SPEC per-sphere value.
#    (Fails before the m32127 fix: the reference had been silently
#    substituted with the finite-N value 0.040485.)
# --------------------------------------------------------------------------- #
def test_case_json_reference_is_spec_per_sphere_value():
    """Guard against the forbidden silent substitution of the spec reference
    with the finite-N value."""
    case_path = os.path.join(_CASE_DIR, "case.json")
    with open(case_path) as f:
        case = json.load(f)
    ref_entry = next(
        r for r in case["ref"]
        if r["quantity"] == "effective_conductivity_ratio"
    )
    spec_value = _per_sphere_ratio()
    # The stored reference must be the spec per-sphere closed form ...
    assert ref_entry["value"] == pytest.approx(spec_value, rel=1e-4)
    # ... and must NOT be the finite-N value (the silent substitution).
    finite_n = _finite_n_ratio()
    assert abs(ref_entry["value"] - finite_n) / finite_n > 0.01


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
