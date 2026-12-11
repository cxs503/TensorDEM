#!/usr/bin/env python3
"""Benchmark: Floating Ice Floe Roll Stiffness (DEM-ICE-FLOE-ROLL-STIFFNESS).

Verifies that the small-angle roll restoring stiffness k_phi of a floating
circular-disk ice floe matches the closed-form analytic value
k_phi = rho_w * g * V_sub * GM.

Physics:
  A floating circular-disk ice floe (R=1 m, t=0.2 m, rho_ice/rho_water=0.9)
  has draft d=0.18 m. The metacentric height GM = R^2/(4d) + d/2 - t/2 = 1.379 m.
  The small-angle roll restoring stiffness is k_phi = rho_w * g * V_sub * GM.

  At larger heel angles the waterplane inertia changes (cos^3(phi) dependence),
  so we use very small angles [0.1, 0.2, 0.3] deg to stay in the true linear
  regime where the waterplane moment of inertia is effectively constant.

Usage:
    PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ROLL-STIFFNESS/run.py \
        --out artifacts/DEM-ICE-FLOE-ROLL-STIFFNESS/results.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

# Ensure the repo src is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensordem.floe_6dof import (
    analytic_metacentric_height,
    analytic_roll_stiffness,
    righting_moment,
)
from tensordem.ice_channel import WaterEnvironment


def run_benchmark(out_path: str) -> dict:
    # --- Parameters ---
    R = 1.0          # m
    t = 0.2          # m
    rho_ice = 900.0  # kg/m3
    rho_water = 1000.0  # kg/m3
    g = 9.81         # m/s2

    # Very small tilt angles to stay within the true linear regime
    # (phi < 0.5 deg) where the waterplane inertia change is negligible.
    # At larger angles the cos^3(phi) dependence of waterplane inertia
    # introduces geometric nonlinearity.
    tilt_degrees = [0.1, 0.2, 0.3]

    # --- Analytic Reference ---
    GM_analytic = analytic_metacentric_height(R, t, rho_ice, rho_water)
    k_phi_analytic = analytic_roll_stiffness(R, t, rho_ice, rho_water, g)
    draught = (rho_ice / rho_water) * t
    V_sub = math.pi * R**2 * draught

    # --- Numerical Measurement ---
    water = WaterEnvironment(
        water_density=rho_water,
        ice_density=rho_ice,
        gravity=g,
    )

    tilts_rad = [math.radians(td) for td in tilt_degrees]
    moments = []
    for phi in tilts_rad:
        M = righting_moment(R, t, phi, water)
        moments.append(M)

    # Linear fit: M = k * phi (forcing through origin)
    # k = sum(phi*M) / sum(phi^2) -- least-squares slope through origin
    phi_arr = np.array(tilts_rad)
    M_arr = np.array(moments)
    k_phi_numerical = float(np.sum(phi_arr * M_arr) / np.sum(phi_arr**2))

    # Derived GM from numerical k_phi
    GM_numerical = k_phi_numerical / (rho_water * g * V_sub)

    # --- Errors ---
    err_k_phi = abs(k_phi_numerical - k_phi_analytic) / abs(k_phi_analytic)
    err_GM = abs(GM_numerical - GM_analytic) / abs(GM_analytic)

    # --- Verdict ---
    rel_tol = 0.05
    pass_k = err_k_phi <= rel_tol
    pass_GM = err_GM <= rel_tol and GM_numerical > 0
    verdict = "PASS" if (pass_k and pass_GM) else "FAIL"

    results = {
        "mission_id": "m31549",
        "round": 2,
        "verdict": verdict,
        "benchmark": "DEM-ICE-FLOE-ROLL-STIFFNESS",
        "params": {
            "R_m": R,
            "t_m": t,
            "rho_ice_kg_m3": rho_ice,
            "rho_water_kg_m3": rho_water,
            "g_m_s2": g,
            "tilt_degrees": tilt_degrees,
            "draft_d_m": draught,
            "V_sub_m3": V_sub,
        },
        "reference": {
            "GM_m": GM_analytic,
            "k_phi_Nm_rad": k_phi_analytic,
            "V_sub_m3": V_sub,
            "GM_source": "Closed form: GM = R^2/(4d) + d/2 - t/2",
            "k_phi_source": "k_phi = rho_w * g * V_sub * GM",
        },
        "measured": {
            "tilt_rad": [float(p) for p in tilts_rad],
            "righting_moment_Nm": [float(m) for m in moments],
            "k_phi_numerical_Nm_rad": k_phi_numerical,
            "GM_numerical_m": GM_numerical,
        },
        "errors": {
            "k_phi_rel_error": err_k_phi,
            "GM_rel_error": err_GM,
            "k_phi_rel_error_pct": f"{err_k_phi:.6%}",
            "GM_rel_error_pct": f"{err_GM:.6%}",
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "rel_tol_pct": f"{rel_tol:.0%}",
            "primary_gate": f"k_phi error {err_k_phi:.6%} {'<= ' if err_k_phi <= rel_tol else '> '} {rel_tol:.0%}",
            "secondary_gate": f"GM error {err_GM:.6%} {'<= ' if err_GM <= rel_tol else '> '} {rel_tol:.0%}, GM>0: {GM_numerical > 0}",
        },
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ROLL-STIFFNESS/run.py --out artifacts/DEM-ICE-FLOE-ROLL-STIFFNESS/results.json",
        "notes": f"Verdict: {verdict}. k_phi error: {err_k_phi:.6%}, GM error: {err_GM:.6%}. Tilt angles: {tilt_degrees} deg (chosen to stay in linear regime where waterplane inertia is constant)."
    }

    # Write results
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark: Floating Ice Floe Roll Stiffness"
    )
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    args = parser.parse_args()
    run_benchmark(args.out)
