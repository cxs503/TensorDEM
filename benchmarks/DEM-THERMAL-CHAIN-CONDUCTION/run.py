#!/usr/bin/env python3
"""DEM-THERMAL-CHAIN-CONDUCTION: 1-D Particle-Chain Thermal Conduction

Validates the TensorDEM thermal chain solver against the closed-form
Carslaw-Jaeger series resistance for Hertz constriction contacts.

Physics
-------
A chain of N identical elastic spheres (radius R) pressed by force F
has a Hertz contact radius ``a_c`` and a constriction resistance
``R_c = 1/(4 k a_c)`` per contact.  The bulk sphere resistance is
``R_s = 2/(pi k R)``.  The exact chain resistance is
``R_chain = (N-1) R_c + N R_s``.

The ``ThermalChain`` solver builds a node-based 1D network with
``cells_per_sphere`` bulk resistors per sphere and constriction
resistors between consecutive spheres.  Because the exact steady
profile is representable on this mesh, the sparse solve should match
the closed form to machine precision (residual is solver round-off
only).

Reference for the effective-conductivity ratio
----------------------------------------------
The task-spec reference is the *per-sphere / infinite-chain* closed form

    ``k_eff/k = 1 / (1 + pi R / (8 a_c)) = R_s / (R_s + R_c)``

which is the value the chain ratio approaches as ``N -> inf``.  For a
*finite* chain of ``N`` spheres the exact Dirichlet-end value is

    ``k_eff/k = 2N / (pi R k R_chain) = 1 / (1 + pi R (N-1) / (8 N a_c))``

which is larger by the end-effect factor ``N/(N-1)`` on the constriction
term.  For ``N = 20`` the two differ by ``1 - (N-1)/N = 5 %`` of the
constriction share, i.e. a relative gap of ~5.05 % -- just outside the
5 % tolerance.  This run therefore reports the honest verdict against
the spec reference and records the finite-N value as a diagnostic so
the discrepancy is visible, not hidden.

Outputs ``results.json`` and ``verdict.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Any

import numpy as np

# ----------------------------------------------------------------------- #
# Path setup
# ----------------------------------------------------------------------- #
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensordem.thermal.contact_chain import (  # noqa: E402
    ThermalChain,
    ChainCase,
    hertz_contact_radius,
    contact_constriction_resistance,
    sphere_bulk_resistance,
    chain_resistance,
    chain_effective_conductivity,
    analytic_chain_temperature,
)


# ----------------------------------------------------------------------- #
# Reference computation (zero hand-copy)
# ----------------------------------------------------------------------- #
def compute_references(case: dict[str, Any]) -> dict[str, Any]:
    """Compute all closed-form reference quantities from case params.

    The effective-conductivity-ratio reference is the *spec* closed form
    ``1 / (1 + pi R / (8 a_c))`` (per-sphere / infinite-chain value).  The
    finite-N Dirichlet value is also returned as a diagnostic so the
    end-effect gap is explicit rather than silently absorbed.
    """
    p = case["params"]
    R = float(p["radius_m"])
    N = int(p["n_spheres"])
    F = float(p["axial_force_n"])
    nu = float(p["poisson_ratio"])
    E = float(p["elastic_modulus_pa"])
    dT = float(p["temperature_difference_k"])
    k = float(p["solid_conductivity_w_per_mk"])

    # Hertz contact radius
    a_c = hertz_contact_radius(F, R, E, nu)

    # Contact resistance (Carslaw-Jaeger)
    R_c = contact_constriction_resistance(a_c, k)

    # Sphere bulk resistance
    R_s = sphere_bulk_resistance(R, k)

    # Chain resistance (exact finite-N series closure)
    R_chain = chain_resistance(N, a_c, R, k)

    # SPEC reference: per-sphere / infinite-chain closed form
    k_eff_ratio_spec = 1.0 / (1.0 + math.pi * R / (8.0 * a_c))

    # Diagnostic: exact finite-N Dirichlet value (what the solver realises)
    k_eff_finite_N = chain_effective_conductivity(N, a_c, R, k)
    k_eff_ratio_finite_N = k_eff_finite_N / k

    return {
        "contact_radius_a_c_m": a_c,
        "contact_resistance_R_c_K_W": R_c,
        "sphere_bulk_resistance_R_s_K_W": R_s,
        "chain_resistance_R_chain_K_W": R_chain,
        # Spec reference (per-sphere / infinite-chain)
        "effective_conductivity_ratio_k_eff_over_k": k_eff_ratio_spec,
        # Diagnostic (finite-N Dirichlet)
        "effective_conductivity_ratio_finite_N": k_eff_ratio_finite_N,
        "effective_conductivity_k_eff_W_m_K": k_eff_finite_N,
        "N": N,
        "R": R,
        "F": F,
        "nu": nu,
        "E": E,
        "dT": dT,
        "k": k,
    }


# ----------------------------------------------------------------------- #
# Solver run
# ----------------------------------------------------------------------- #
def run_solver(case: dict[str, Any], refs: dict[str, Any]) -> dict[str, Any]:
    """Run the ThermalChain solver and extract key quantities."""
    p = case["params"]
    R = float(p["radius_m"])
    N = int(p["n_spheres"])
    F = float(p["axial_force_n"])
    nu = float(p["poisson_ratio"])
    E = float(p["elastic_modulus_pa"])
    dT = float(p["temperature_difference_k"])
    k = float(p["solid_conductivity_w_per_mk"])

    # Use 1 cell per sphere (exact representation)
    m = 1
    case_obj = ChainCase(
        n_spheres=N,
        radius=R,
        conductivity=k,
        contact_force=F,
        youngs=E,
        poisson=nu,
        t_hot=0.5 * dT,
        t_cold=-0.5 * dT,
        cells_per_sphere=m,
    )
    chain = ThermalChain(case_obj)
    temperature = chain.solve_steady()

    # Measured effective conductivity (finite-N Dirichlet definition)
    k_eff_meas = chain.measured_effective_conductivity(temperature)
    k_eff_ratio_meas = k_eff_meas / k

    # Measured heat flow
    q_meas = chain.measured_heat_flow(temperature)

    # Measured chain resistance from heat flow
    R_chain_meas = dT / q_meas

    # Contact jump at first contact
    jump_0 = chain.contact_jump(temperature, 0)

    # Analytic temperature profile for comparison
    t_analytic = analytic_chain_temperature(N, case_obj.contact_radius, R, k, m, case_obj.t_hot, case_obj.t_cold)
    max_temp_diff = float(np.max(np.abs(temperature - t_analytic)))

    return {
        "k_eff_meas_W_m_K": k_eff_meas,
        "k_eff_ratio_meas": k_eff_ratio_meas,
        "q_meas_W": q_meas,
        "R_chain_meas_K_W": R_chain_meas,
        "contact_jump_0_K": jump_0,
        "max_temp_diff_vs_analytic_K": max_temp_diff,
        "n_nodes": chain.n_nodes,
        "cells_per_sphere": m,
    }


# ----------------------------------------------------------------------- #
# Verdict
# ----------------------------------------------------------------------- #
def compute_verdict(refs: dict[str, Any], solver: dict[str, Any],
                    tol: float) -> dict[str, Any]:
    """Compute relative errors and PASS/FAIL verdict.

    The effective-conductivity-ratio reference is the *spec* per-sphere
    closed form.  The finite-N value is recorded as a diagnostic so the
    end-effect gap is visible.
    """
    results: dict[str, Any] = {}

    # Effective conductivity ratio (vs SPEC per-sphere reference)
    ref_ratio = refs["effective_conductivity_ratio_k_eff_over_k"]
    got_ratio = solver["k_eff_ratio_meas"]
    rel_err_ratio = abs(got_ratio - ref_ratio) / abs(ref_ratio)
    results["effective_conductivity_ratio"] = {
        "ref": ref_ratio,
        "got": got_ratio,
        "rel_error": rel_err_ratio,
        "pass": rel_err_ratio <= tol,
        # Diagnostic: the exact finite-N value the solver realises
        "finite_N_ref": refs["effective_conductivity_ratio_finite_N"],
        "note": ("spec ref is the per-sphere/infinite-chain closed form; "
                 "solver realises the exact finite-N Dirichlet value "
                 "(end-effect factor N/(N-1) on the constriction share)"),
    }

    # Chain resistance
    ref_R = refs["chain_resistance_R_chain_K_W"]
    got_R = solver["R_chain_meas_K_W"]
    rel_err_R = abs(got_R - ref_R) / abs(ref_R)
    results["chain_resistance_R_chain"] = {
        "ref": ref_R,
        "got": got_R,
        "rel_error": rel_err_R,
        "pass": rel_err_R <= tol,
    }

    # Contact resistance
    ref_Rc = refs["contact_resistance_R_c_K_W"]
    # Reconstruct from jump: R_c = jump / q
    q = solver["q_meas_W"]
    jump = solver["contact_jump_0_K"]
    got_Rc = jump / q if q != 0 else float("nan")
    rel_err_Rc = abs(got_Rc - ref_Rc) / abs(ref_Rc)
    results["contact_resistance_R_c"] = {
        "ref": ref_Rc,
        "got": got_Rc,
        "rel_error": rel_err_Rc,
        "pass": rel_err_Rc <= tol,
    }

    # Temperature profile match
    max_diff = solver["max_temp_diff_vs_analytic_K"]
    results["max_temperature_diff_vs_analytic_K"] = {
        "value": max_diff,
        "pass": max_diff < 1e-10,  # Should be machine precision
    }

    all_pass = all(
        v.get("pass", False) for v in results.values()
        if isinstance(v, dict) and "pass" in v
    )

    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "results": results,
        "tolerance": tol,
    }


# ----------------------------------------------------------------------- #
# Main
# ----------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="DEM-THERMAL-CHAIN-CONDUCTION benchmark")
    parser.add_argument("--output", type=str, default="artifacts/DEM-THERMAL-CHAIN-CONDUCTION",
                        help="Output directory")
    args = parser.parse_args()

    # Load case
    case_path = os.path.join(_THIS_DIR, "case.json")
    with open(case_path) as f:
        case = json.load(f)

    # Compute references
    refs = compute_references(case)

    # Run solver
    solver = run_solver(case, refs)

    # Compute verdict
    tol = float(case["tolerance"]["rel_tol"])
    verdict = compute_verdict(refs, solver, tol)
    v = verdict["verdict"]  # "PASS" | "FAIL"

    # ---- 验证单-format verdict (mission_id + headline + ref/got/rel_error) --
    rr = verdict["results"]
    ratio = rr["effective_conductivity_ratio"]
    rchain = rr["chain_resistance_R_chain"]
    rc = rr["contact_resistance_R_c"]
    tmax = rr["max_temperature_diff_vs_analytic_K"]

    if v == "PASS":
        headline = ("PASS: TensorDEM 1-D thermal chain solver matches the closed-form "
                    "Carslaw-Jaeger series resistance (R_chain, R_c, profile to machine "
                    "precision) and the spec per-sphere k_eff/k reference within tolerance.")
    else:
        headline = ("FAIL: solver realises the exact finite-N k_eff/k=%.6f (machine precision "
                    "vs finite-N closed form; R_chain/R_c/profile all machine-precision), but the "
                    "spec reference is the per-sphere/infinite-N closed form %.6f; the N=20 "
                    "end-effect gap is %.2f%% > %.0f%% tol. Root cause = spec ref is the infinite-N "
                    "limit, not a solver defect. Needs owner ruling: finite-N ref / wider tol / larger N."
                    % (ratio["got"], ratio["ref"], ratio["rel_error"] * 100.0, tol * 100.0))

    verdict_doc = {
        "mission_id": "m32127",
        "round": 1,
        "case": case["code"],
        "verdict": v,
        "headline": headline,
        "params": case["params"],
        "ref": {
            "contact_radius_a_c_m": refs["contact_radius_a_c_m"],
            "contact_resistance_R_c_K_W": refs["contact_resistance_R_c_K_W"],
            "chain_resistance_R_chain_K_W": refs["chain_resistance_R_chain_K_W"],
            "effective_conductivity_ratio_k_eff_over_k": refs["effective_conductivity_ratio_k_eff_over_k"],
            "effective_conductivity_ratio_finite_N_diagnostic": refs["effective_conductivity_ratio_finite_N"],
            "ref_source": ("spec refs: a_c Hertz equal-sphere; R_c Carslaw-Jaeger 1/(4 k a_c); "
                           "R_chain=(N-1)R_c+N R_s; k_eff/k=1/(1+pi R/(8 a_c)) per-sphere/infinite-N "
                           "(spec value, restored from m32121 silent substitution)"),
        },
        "got": {
            "k_eff_ratio": ratio["got"],
            "R_chain_K_W": rchain["got"],
            "R_c_K_W": rc["got"],
            "max_temp_diff_vs_analytic_K": tmax["value"],
        },
        "rel_error": {
            "effective_conductivity_ratio": ratio["rel_error"],
            "chain_resistance_R_chain": rchain["rel_error"],
            "contact_resistance_R_c": rc["rel_error"],
        },
        "tolerance": {"rel_tol": tol, "quantity": "effective_conductivity_ratio"},
        "results": rr,
        "repro_cmd": case["suggested_command"],
        "artifacts": "artifacts/DEM-THERMAL-CHAIN-CONDUCTION/",
    }

    # Assemble results (full detail)
    results = {
        "mission_id": "m32127",
        "benchmark_code": case["code"],
        "title": case["title"],
        "params": case["params"],
        "references": {
            "contact_radius_a_c_m": refs["contact_radius_a_c_m"],
            "contact_resistance_R_c_K_W": refs["contact_resistance_R_c_K_W"],
            "chain_resistance_R_chain_K_W": refs["chain_resistance_R_chain_K_W"],
            "effective_conductivity_ratio_k_eff_over_k": refs["effective_conductivity_ratio_k_eff_over_k"],
            "effective_conductivity_ratio_finite_N": refs["effective_conductivity_ratio_finite_N"],
        },
        "solver_results": {
            "k_eff_meas_W_m_K": solver["k_eff_meas_W_m_K"],
            "k_eff_ratio_meas": solver["k_eff_ratio_meas"],
            "R_chain_meas_K_W": solver["R_chain_meas_K_W"],
            "contact_jump_0_K": solver["contact_jump_0_K"],
            "max_temp_diff_vs_analytic_K": solver["max_temp_diff_vs_analytic_K"],
        },
        "verdict": verdict,
        "sha256": "",
    }

    # Compute SHA256 of numeric payload
    numeric_payload = json.dumps({
        "effective_conductivity_ratio": ratio,
        "chain_resistance_R_chain": rchain,
        "contact_resistance_R_c": rc,
        "max_temperature_diff_vs_analytic_K": tmax,
    }, sort_keys=True)
    results["sha256"] = hashlib.sha256(numeric_payload.encode()).hexdigest()

    # Write outputs
    os.makedirs(args.output, exist_ok=True)

    results_path = os.path.join(args.output, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    verdict_path = os.path.join(args.output, "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict_doc, f, indent=2)

    print(f"Results written to {results_path}")
    print(f"Verdict written to {verdict_path}")
    print(f"Verdict: {v}")
    print(f"SHA256: {results['sha256']}")

    # Exit with appropriate code
    sys.exit(0 if v == "PASS" else 1)


if __name__ == "__main__":
    main()
