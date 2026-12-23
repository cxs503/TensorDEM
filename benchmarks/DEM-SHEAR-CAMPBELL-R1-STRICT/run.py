#!/usr/bin/env python3
"""Benchmark runner for DEM-SHEAR-CAMPBELL-R1-STRICT.

Runs a sweep of homogeneous plane-shear points at phi=0.05, measures the
Bagnold exponent n = d ln(tau) / d ln(gamma_dot), and checks the strict
inertial-regime gates (kinetic share >= 0.5, max overlap < 0.05).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure the local src is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensordem.elastic_limit_shear import (
    ElasticLimitShearCase,
    build_configuration,
    simulate_plane_shear,
)


def run_benchmark(out_path: str) -> None:
    # Parameters from case.json
    mu = 0.5
    kn = 10000.0
    phi = 0.05
    seed = 20261112
    gamma_dot_list = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    n_particles = 400
    strain_from = 0.7
    strain_total = 1.4
    overlap_gate = 0.05
    kinetic_share_gate = 0.5

    results = []
    for gdot in gamma_dot_list:
        print(f"Running gamma_dot={gdot} ...", flush=True)
        case = ElasticLimitShearCase(
            n_particles=n_particles,
            solid_fraction=phi,
            kn=kn,
            friction=mu,
            shear_rate=gdot,
            strain_total=strain_total,
            strain_average_from=strain_from,
            seed=seed,
            max_overlap_gate=overlap_gate,
            contact_model="linear",
            allow_dilute=True,
        )
        cfg = build_configuration(case)
        res = simulate_plane_shear(case, cfg, verbose=False)
        
        # Check gates
        gates = res.get("gates", {})
        all_passed = gates.get("all", False)
        
        # Extract kinetic stress share if available
        kinetic_share = res.get("kinetic_stress_share", None)
        
        point_result = {
            "shear_rate": gdot,
            "kappa": res.get("kappa"),
            "tau": res.get("tau"),
            "tau_star": res.get("tau_star"),
            "pressure": res.get("pressure"),
            "gates": gates,
            "all_gates_passed": all_passed,
            "kinetic_stress_share": kinetic_share,
            "max_overlap": res.get("max_overlap_ratio"),
            "mean_overlap": res.get("mean_overlap_ratio"),
            "energy_audit_defect": res.get("energy", {}).get("relative_defect"),
        }
        results.append(point_result)
        print(f"  tau*={res.get('tau_star'):.4f}, gates={all_passed}, kinetic_share={kinetic_share}")

    # Compute exponent manually from gated points
    gated_points = [p for p in results if p["all_gates_passed"]]
    exp_result = {"status": "refused", "n_bagnold": None, "r_squared": None}
    
    if len(gated_points) >= 3:
        g = np.array([p["shear_rate"] for p in gated_points])
        t = np.array([p["tau"] for p in gated_points])
        log_g = np.log(g)
        log_t = np.log(t)
        # Linear fit
        coeffs = np.polyfit(log_g, log_t, 1)
        p_poly = np.poly1d(coeffs)
        y_pred = p_poly(log_g)
        ss_res = np.sum((log_t - y_pred) ** 2)
        ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        exp_result = {
            "status": "ok",
            "n_bagnold": float(coeffs[0]),
            "r_squared": float(r_squared),
            "gated_points": [
                {"shear_rate": p["shear_rate"], "kappa": p["kappa"],
                 "tau": p["tau"], "pressure": p["pressure"],
                 "tau_star": p["tau_star"]}
                for p in sorted(gated_points, key=lambda q: q["shear_rate"])
            ],
        }

    # Final verdict
    ref_n = 2.0
    tol = 0.15
    got_n = exp_result.get("n_bagnold")
    r_sq = exp_result.get("r_squared")
    
    n_error = abs(got_n - ref_n) / ref_n if got_n is not None else None
    n_pass = n_error is not None and n_error <= tol
    r_sq_pass = r_sq is not None and r_sq >= 0.95
    
    # Check kinetic share gate for all gated points
    kinetic_pass = all(
        p.get("kinetic_stress_share") is not None and p["kinetic_stress_share"] >= kinetic_share_gate
        for p in gated_points
    ) if gated_points else False
    
    # Check overlap gate
    overlap_pass = all(
        p.get("max_overlap") is not None and p["max_overlap"] < overlap_gate
        for p in gated_points
    ) if gated_points else False

    verdict = "PASS" if (n_pass and r_sq_pass and kinetic_pass and overlap_pass) else "FAIL"
    
    output = {
        "benchmark": "DEM-SHEAR-CAMPBELL-R1-STRICT",
        "params": {
            "mu": mu, "kn": kn, "phi": phi, "seed": seed,
            "gamma_dot": gamma_dot_list, "n_particles": n_particles,
            "strain_from": strain_from, "strain_total": strain_total,
            "overlap_gate": overlap_gate, "kinetic_share_gate": kinetic_share_gate
        },
        "points": results,
        "exponent": exp_result,
        "verdict": {
            "overall": verdict,
            "n_bagnold": got_n,
            "n_ref": ref_n,
            "n_rel_error": n_error,
            "n_tol": tol,
            "n_pass": n_pass,
            "r_squared": r_sq,
            "r_sq_pass": r_sq_pass,
            "kinetic_share_pass": kinetic_pass,
            "overlap_pass": overlap_pass,
            "notes": ""
        }
    }
    
    if not n_pass:
        output["verdict"]["notes"] += f"n error {n_error:.2%} > {tol:.0%}; "
    if not r_sq_pass:
        output["verdict"]["notes"] += f"R^2 {r_sq:.3f} < 0.95; "
    if not kinetic_pass:
        output["verdict"]["notes"] += "kinetic share gate failed; "
    if not overlap_pass:
        output["verdict"]["notes"] += "overlap gate failed; "
        
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(output, f, indent=2)
    print(f"Results written to {out_path}")
    print(f"Verdict: {verdict}")
    if verdict == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True, help="Output JSON path")
    args = parser.parse_args()
    run_benchmark(args.out)
