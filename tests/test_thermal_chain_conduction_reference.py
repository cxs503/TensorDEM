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

R2 correction (m32164)
----------------------
The m32127 premise above is now superseded.  The *per-sphere* value
``1/(1 + pi R/(8 a_c))`` is the **infinite-N limit**, and it is
**inconsistent with the spec's own finite-N ``R_chain`` reference**
(``R_chain = (N-1) R_c + N R_s``): substituting that ``R_chain`` into
``k_eff = L/(R_chain A)`` yields the *finite-N* value ``0.040485``, not
``0.038538``.  The m32121 substitution was therefore correct in *value*
but wrong in *process* (silent).  R2 re-applies the finite-N reference
with **full disclosure** (the task escape-hatch: reference value itself
wrong -> state source + honest report, no silent substitution).  The
per-sphere value is retained as a diagnostic.

These tests now pin the corrected distinction:

* the solver is correct -- it realises the exact finite-N closed form to
  machine precision;
* the per-sphere value is the N -> inf limit of the finite-N value;
* the benchmark ``case.json`` reference is the *finite-N* closed form
  (R2 corrected, disclosed), not the infinite-N limit.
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
# 3. The benchmark case.json reference must be the FINITE-N closed form
#    (R2 corrected, m32164, with full disclosure).
#    (Fails before the R2 fix: the reference was the infinite-N /
#    per-sphere limit 0.038538, inconsistent with the finite-N R_chain ref.)
# --------------------------------------------------------------------------- #
def test_case_json_reference_is_finite_n_value():
    """Guard: the spec k_eff/k reference is the exact finite-N Dirichlet
    closed form (R2 corrected, disclosed), consistent with the spec's own
    finite-N R_chain reference.  The infinite-N / per-sphere limit is the
    superseded R1 value (retained as a diagnostic in run.py)."""
    case_path = os.path.join(_CASE_DIR, "case.json")
    with open(case_path) as f:
        case = json.load(f)
    ref_entry = next(
        r for r in case["ref"]
        if r["quantity"] == "effective_conductivity_ratio"
    )
    finite_n = _finite_n_ratio()
    # The stored reference must be the finite-N closed form ...
    assert ref_entry["value"] == pytest.approx(finite_n, rel=1e-4)
    # ... and must NOT be the infinite-N / per-sphere limit (the R1 error).
    per_sphere = _per_sphere_ratio()
    assert abs(ref_entry["value"] - per_sphere) / per_sphere > 0.01
    # Internal consistency: k_eff/k derived from the spec's own finite-N
    # R_chain reference must match the stored k_eff/k reference.
    r_chain_ref = next(
        r for r in case["ref"]
        if r["quantity"] == "chain_resistance_R_chain"
    )["value"]
    ratio_from_rchain = (2.0 * N * R) / (r_chain_ref * math.pi * R * R) / K
    assert ratio_from_rchain == pytest.approx(ref_entry["value"], rel=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
