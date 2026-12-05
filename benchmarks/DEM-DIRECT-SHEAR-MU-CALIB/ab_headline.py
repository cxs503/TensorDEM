#!/usr/bin/env python
"""Diagnostic A/B probe for DEM-DIRECT-SHEAR-MU-CALIB (m30353).

Runs the headline point (mu_p=0.5, sigma_n=4000 Pa) with the documented
protocol (consol_time=0.04 per case.json) and dumps the full tau/sigma
history so the stationarity-gate failure mode can be inspected.

Usage (cluster or local):
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/ab_headline.py
Writes artifacts/ab_headline.json (gamma/tau/sigma histories + headline mu).
"""
import json
import os
import sys
import time

BENCH = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCH, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tensordem.shear_cell import (  # noqa: E402
    ShearCellCase,
    prepare_bed,
    simulate_shear_cell,
)


def main():
    with open(os.path.join(BENCH, "case.json")) as fh:
        case_doc = json.load(fh)
    p = case_doc["params"]
    knots = {k: v for k, v in
             case_doc["protocol"]["protocol_knots_not_in_spec"].items()
             if k != "note"}
    hl = case_doc["protocol"]["headline_point"]
    case = ShearCellCase(
        radius=p["radius"], density=p["density"], mu=hl["mu_p"],
        restitution=p["restitution"], kn=p["kn"], kt_ratio=p["kt_over_kn"],
        dt=p["dt"], seed=p["seed"], box_width=p["box_width"],
        box_depth=p["box_depth"], fill_height=p["fill_height"],
        shear_velocity=p["shear_velocity"],
        shear_strain_target=p["shear_strain_target"],
        normal_stress=hl["sigma_n_pa"],
        stationarity_tol=p["stationarity_tol"], diagnostics=False, **knots)
    print("consol_time:", case.consol_time, flush=True)
    t0 = time.time()
    bed = prepare_bed(case)
    print("bed: n=%d steps=%d packing=%.4f top=%.5f (%.1fs)" % (
        bed["n_particles"], bed["steps"], bed["packing_fraction"],
        bed["bed_top"], time.time() - t0), flush=True)
    t1 = time.time()
    out = simulate_shear_cell(case, bed=bed)
    print("headline: mu=%.4f sigma=%.1f tau=%.1f valid=%s drift=%+.4f (%.1fs)" % (
        out["mu_macro"], out["normal_stress_measured"], out["shear_stress"],
        out["valid"], out["shear_stress_drift_rel"], time.time() - t1), flush=True)
    art = os.path.join(BENCH, "artifacts")
    os.makedirs(art, exist_ok=True)
    json.dump({
        "protocol": {"consol_time": case.consol_time, "seed": p["seed"],
                     "dt": p["dt"], "mu_p": hl["mu_p"],
                     "sigma_n_pa": hl["sigma_n_pa"]},
        "bed": {"n_particles": bed["n_particles"], "steps": bed["steps"],
                "packing_fraction": bed["packing_fraction"],
                "bed_top_m": bed["bed_top"]},
        "headline": {
            "mu_macro": out["mu_macro"],
            "sigma_pa": out["normal_stress_measured"],
            "tau_pa": out["shear_stress"],
            "valid": out["valid"],
            "invalid_reason": out["invalid_reason"],
            "drift_rel": out["shear_stress_drift_rel"],
            "r_squared": out["r_squared"],
            "inertial_number": out["inertial_number"],
            "shear_rate_actual": out["shear_rate_actual"],
            "bed_height_mean": out["bed_height_mean"],
        },
        "gamma": out["shear_strain_history"],
        "tau": out["shear_stress_history"],
        "sigma": out["normal_stress_history"],
    }, open(os.path.join(art, "ab_headline.json"), "w"), indent=1)
    print("saved artifacts/ab_headline.json", flush=True)


if __name__ == "__main__":
    main()
