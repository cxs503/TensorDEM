#!/usr/bin/env python3
"""One-click reproducible runner for BENCH-DEM-SHEAR-CAMPBELL-R1-BAGNOLD.

Runs the Hertz-contact shear-rate sweep of the Lees-Edwards plane-shear apparatus
(tensordem.elastic_limit_shear), measures the Bagnold exponent
n = d ln(tau)/d ln(gamma_dot), and writes results.json.

Usage (from the repo root):
    PYTHONPATH=src python3 benchmarks/DEM-SHEAR-CAMPBELL-R1-BAGNOLD/run.py
    # optional overrides:
    ... run.py --n 4000 --young-modulus 100000 --gdot 5,10,20,40,80 --out results.json

Decision rule (predeclared in case.json):
    PASS iff |n_gated - 2.0|/2.0 <= 0.15 AND >= 1 gated point with kappa <= 1.0.
    n_gated = log-log slope of tau vs gamma_dot over points passing ALL gates.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase, simulate_plane_shear)

REF_N = 2.0
REL_TOL = 0.15
KAPPA_INERTIAL = 1.0


def loglog_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2 or np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)) \
            or np.any(x <= 0) or np.any(y <= 0):
        return None
    b, _ = np.polyfit(np.log(x), np.log(y), 1)
    return float(b)


def run_point(kn, gdot, p, seed):
    case = ElasticLimitShearCase(
        n_particles=p["num_particles"], solid_fraction=p["solid_fraction"],
        kn=kn, shear_rate=gdot, strain_total=p["strain_total"],
        strain_average_from=p["strain_average_from"],
        dt_factor=p["dt_factor"], restitution=p["restitution"],
        friction=p["friction"], seed=seed,
        contact_model=p["contact_model"],
        young_modulus=p.get("young_modulus", 10000.0),
        poisson_ratio=p.get("poisson_ratio", 0.3))
    t0 = time.time()
    out = simulate_plane_shear(case, verbose=False)
    return {
        "kn": kn, "gamma_dot": gdot, "kappa": out["kappa"],
        "tau": out["tau"], "tau_star": out["tau_star"],
        "pressure": out["pressure"], "I": out["I"],
        "coordination": out["coordination"],
        "kinetic_stress_share": out["kinetic_stress_share"],
        "mean_overlap_ratio": out["mean_overlap_ratio"],
        "max_overlap_ratio": out["max_overlap_ratio"],
        "steady_drift_tau": out["steady_drift_tau"],
        "energy_defect": out["energy"]["relative_defect"],
        "gates": out["gates"], "runtime_s": time.time() - t0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--young-modulus", type=float, default=None)
    ap.add_argument("--gdot", type=str, default=None,
                    help="comma-separated shear rates")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=str, default=str(HERE / "results.json"))
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    n = args.n or p["num_particles"]
    young_modulus = args.young_modulus or p.get("young_modulus", 10000.0)
    gdot_list = ([float(v) for v in args.gdot.split(",")]
                 if args.gdot else case["design"]["gdot_sweep"])
    seed = args.seed if args.seed is not None else p["seed"]

    points = []
    for gdot in gdot_list:
        rec = run_point(young_modulus, gdot, {**p, "num_particles": n}, seed)
        points.append(rec)
        print(json.dumps({k: rec[k] for k in
                          ("gamma_dot", "kappa", "tau", "tau_star",
                           "mean_overlap_ratio", "gates")}), flush=True)

    gated = [q for q in points if q["gates"]["all"]]
    n_gated = loglog_slope([q["gamma_dot"] for q in gated],
                           [q["tau"] for q in gated]) if len(gated) >= 3 else None
    n_all = loglog_slope([q["gamma_dot"] for q in points],
                         [q["tau"] for q in points]) if len(points) >= 3 else None
    # local (pairwise) exponents, for the report
    local = []
    for a, b in zip(sorted(points, key=lambda q: q["gamma_dot"])[:-1],
                    sorted(points, key=lambda q: q["gamma_dot"])[1:]):
        s = loglog_slope([a["gamma_dot"], b["gamma_dot"]],
                         [a["tau"], b["tau"]])
        local.append({"gdot_lo": a["gamma_dot"], "gdot_hi": b["gamma_dot"],
                      "kappa_lo": b["kappa"], "kappa_hi": a["kappa"],
                      "n_local": s})

    kappa_gated = [q["kappa"] for q in gated]
    reaches_inertial = any(k <= KAPPA_INERTIAL for k in kappa_gated)
    rel_err = (abs(n_gated - REF_N) / REF_N
               if n_gated is not None else None)
    verdict = "PASS" if (n_gated is not None and rel_err <= REL_TOL
                         and reaches_inertial) else "FAIL"

    out = {
        "case": case["code"], "mission_id": case["mission_id"],
        "round": case["round"], "ref_n": REF_N, "rel_tol": REL_TOL,
        "young_modulus": young_modulus, "n_particles": n, "seed": seed,
        "contact_model": p["contact_model"],
        "points": points,
        "n_gated": n_gated, "n_all_points": n_all,
        "local_exponents": local,
        "n_gated_points": len(gated), "n_total_points": len(points),
        "kappa_gated_min": min(kappa_gated) if kappa_gated else None,
        "kappa_gated_max": max(kappa_gated) if kappa_gated else None,
        "reaches_inertial_kappa_le_1": reaches_inertial,
        "rel_error_n_gated": rel_err,
        "verdict": verdict,
        "wall_note": ("overlap-validity gate (mean_overlap_ratio<=0.12) is the "
                     "wall: points with kappa below the lowest gated kappa are "
                     "outside the spring model's validity and are excluded "
                     "from n_gated"),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("VERDICT:", verdict, "n_gated=", n_gated, "n_all=", n_all,
          "kappa_gated_min=", out["kappa_gated_min"], flush=True)


if __name__ == "__main__":
    main()
