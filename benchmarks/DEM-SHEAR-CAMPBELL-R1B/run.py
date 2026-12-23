#!/usr/bin/env python3
"""CASE-DEM-SHEAR-CAMPBELL-R1B: Bagnold exponent via reduced concentration.

This script runs the homogeneous plane-shear sweep at phi=0.6 (reduced from
the standard 0.80) to reach the inertial branch where tau ~ gamma_dot^2 (n=2).

Usage
-----
    python benchmarks/DEM-SHEAR-CAMPBELL-R1B/run.py --out artifacts/DEM-SHEAR-CAMPBELL-R1B/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

# Add src to path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (
    ElasticLimitShearCase, simulate_plane_shear)


def _jsonable(obj):
    """Drop the raw state arrays and numpy scalars; keep numbers and flags."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != "final_state"}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def run_point(case: ElasticLimitShearCase) -> dict:
    """Run a single shear point and return results."""
    res = simulate_plane_shear(case, verbose=False)
    return res


def main():
    parser = argparse.ArgumentParser(description="Run DEM-SHEAR-CAMPBELL-R1B")
    parser.add_argument("--out", type=str, default="artifacts/DEM-SHEAR-CAMPBELL-R1B/results.json",
                        help="Output JSON path")
    args = parser.parse_args()

    # Load case config
    case_path = HERE / "case.json"
    with open(case_path) as f:
        case_cfg = json.load(f)

    params = case_cfg["params"]
    ref = case_cfg["ref"]
    tol = case_cfg["tolerance"]

    # Extract parameters
    mu = params["mu"]
    kn = params["k_n"]
    phi = params["phi"]
    seed = params["seed"]
    dt_factor = params["dt_factor"]
    gamma_dots = params["gamma_dot"]
    size_ratio = params["size_ratio"]
    n_particles = params["n_particles"]
    restitution = params["restitution"]
    strain_from = params["strain_from"]
    strain_total = params["strain_total"]
    overlap_gate = float(re.search(r"([0-9]*\.?[0-9]+)", params["overlap_gate"].split("<")[1]).group(1))

    print(f"Running DEM-SHEAR-CAMPBELL-R1B")
    print(f"  phi={phi}, kn={kn}, n_particles={n_particles}, seed={seed}")
    print(f"  gamma_dot={gamma_dots}")
    print(f"  overlap_gate < {overlap_gate}")

    results = []
    for gdot in gamma_dots:
        print(f"  Running gdot={gdot} ...", end=" ", flush=True)
        t0 = time.time()
        
        case = ElasticLimitShearCase(
            n_particles=n_particles,
            solid_fraction=phi,
            kn=kn,
            shear_rate=gdot,
            size_ratio=size_ratio,
            restitution=restitution,
            friction=mu,
            density=1.0,
            small_diameter=1.0,
            strain_total=strain_total,
            strain_average_from=strain_from,
            dt_factor=dt_factor,
            seed=seed,
            allow_dilute=True,
        )
        
        res = run_point(case)
        elapsed = time.time() - t0
        
        # Check gates
        max_overlap = res.get("max_overlap_ratio", 1.0)
        kinetic_share = res.get("kinetic_stress_share", 0.0)
        pass_overlap = max_overlap < overlap_gate
        pass_kinetic = kinetic_share >= 0.5
        
        rec = {
            "gamma_dot": gdot,
            "tau": res.get("tau"),
            "pressure": res.get("pressure"),
            "tau_star": res.get("tau_star"),
            "mu_eff": res.get("mu_eff"),
            "coordination": res.get("coordination"),
            "max_overlap_ratio": max_overlap,
            "kinetic_stress_share": kinetic_share,
            "gates": {
                "overlap": pass_overlap,
                "kinetic": pass_kinetic,
                "all": pass_overlap and pass_kinetic
            },
            "runtime_s": elapsed
        }
        results.append(rec)
        print(f"tau={rec['tau']:.4f}, overlap={max_overlap:.4f}, kinetic={kinetic_share:.4f}, gates={rec['gates']}")

    # Filter gated points
    gated = [r for r in results if r["gates"]["all"]]
    print(f"\nGated points: {len(gated)} / {len(results)}")
    
    if len(gated) < 2:
        verdict = "FAIL"
        notes = f"Insufficient gated points ({len(gated)} < 2) to fit exponent."
        got_exponent = None
        rel_error = None
    else:
        # Fit ln(tau) vs ln(gamma_dot)
        gdots = np.array([r["gamma_dot"] for r in gated])
        taus = np.array([r["tau"] for r in gated])
        
        # Remove zeros/nans
        valid = np.isfinite(gdots) & np.isfinite(taus) & (gdots > 0) & (taus > 0)
        gdots = gdots[valid]
        taus = taus[valid]
        
        if len(gdots) < 2:
            verdict = "FAIL"
            notes = "Insufficient valid points for fit."
            got_exponent = None
            rel_error = None
        else:
            log_gdots = np.log(gdots)
            log_taus = np.log(taus)
            coeffs = np.polyfit(log_gdots, log_taus, 1)
            got_exponent = float(coeffs[0])
            
            # Reference
            ref_value = ref["bagnold_exponent"]["value"]
            rel_error = abs(got_exponent - ref_value) / abs(ref_value)
            
            if rel_error <= tol["rel_tol"]:
                verdict = "PASS"
                notes = f"Bagnold exponent n={got_exponent:.4f} matches ref={ref_value} within tol={tol['rel_tol']}."
            else:
                verdict = "FAIL"
                notes = f"Bagnold exponent n={got_exponent:.4f} deviates from ref={ref_value} by rel_error={rel_error:.4f} > tol={tol['rel_tol']}."

    # Write results
    outdir = Path(args.out).parent
    outdir.mkdir(parents=True, exist_ok=True)
    
    output = {
        "case": "DEM-SHEAR-CAMPBELL-R1B",
        "params": params,
        "points": results,
        "gated_points": gated,
        "fit": {
            "n_gated": len(gated),
            "bagnold_exponent": got_exponent,
            "reference_value": ref["bagnold_exponent"]["value"],
            "relative_error": rel_error,
            "tolerance": tol["rel_tol"],
            "verdict": verdict,
            "notes": notes
        }
    }
    
    with open(args.out, "w") as f:
        json.dump(_jsonable(output), f, indent=2)
        
    print(f"\nResults written to {args.out}")
    print(f"Verdict: {verdict}")
    print(f"Notes: {notes}")

if __name__ == "__main__":
    main()
