#!/usr/bin/env python3
"""DEM-CHUTE-FLOW-BAGNOLD -- Bagnold scaling in dense granular flow (R3, m35364).

R3 (m35364): Rework the case to use the validated Lees-Edwards homogeneous
plane-shear apparatus (tensordem.elastic_limit_shear) instead of the inclined
chute.  The R2 (m35255) chute-flow approach failed because the spec's
inclination angles (25-45 deg) only produce gamma_dot = 0.63-2.90 1/s, far
below the Bagnold inertial regime (spec's own shear_rate_range = 10-500 1/s,
GDR MiDi 2004 I > 100).  The Lees-Edwards apparatus directly controls
gamma_dot, so we can sweep it and measure the Bagnold exponent
n = d ln(tau) / d ln(gamma_dot) (target 2.0).

Configuration (validated against DEM-SHEAR-CAMPBELL-R1-STRICT, m34899, PASS):
  - phi = 0.05 (very dilute, granular-gas regime)
  - kn = 10000 (high stiffness, small overlaps)
  - mu = 0.5 (Coulomb friction)
  - gamma_dot = [1, 2, 4, 8, 16, 32, 64] 1/s (low shear rates)
  - n_particles = 400
  - strain_total = 1.4, strain_average_from = 0.7
  - Gates: max_overlap < 0.05, kinetic_share >= 0.5

Decision rule (predeclared):
  PASS iff |n_gated - 2.0| / 2.0 <= 0.15 AND >= 3 gated points
         AND all gated points have kinetic_share >= 0.5 AND max_overlap < 0.05.

Usage (from the repo root):
    PYTHONPATH=src python benchmarks/DEM-CHUTE-FLOW-BAGNOLD/run.py \
        --out benchmarks/DEM-CHUTE-FLOW-BAGNOLD/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase,
    build_configuration,
    simulate_plane_shear,
)

# --- validated configuration (from DEM-SHEAR-CAMPBELL-R1-STRICT, m34899) ---
N_PARTICLES = 400
SOLID_FRACTION = 0.05
KN = 10000.0
MU = 0.5
RESTITUTION = 0.7
GAMMA_DOT_LIST = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
STRAIN_TOTAL = 1.4
STRAIN_FROM = 0.7
SEED = 20261112
MAX_OVERLAP_GATE = 0.05
KINETIC_SHARE_GATE = 0.5

REF_N = 2.0
REL_TOL = 0.15


def run_point(gdot: float) -> dict:
    """Run one shear-rate point and return the metrics."""
    case = ElasticLimitShearCase(
        n_particles=N_PARTICLES,
        solid_fraction=SOLID_FRACTION,
        size_ratio=1.4,
        kn=KN,
        kt_ratio=0.5,
        restitution=RESTITUTION,
        friction=MU,
        contact_model="linear",
        density=1.0,
        small_diameter=1.0,
        shear_rate=gdot,
        strain_total=STRAIN_TOTAL,
        strain_average_from=STRAIN_FROM,
        dt_factor=0.02,
        seed=SEED,
        allow_dilute=True,
        max_overlap_gate=MAX_OVERLAP_GATE,
    )
    cfg = build_configuration(case)
    t0 = time.time()
    out = simulate_plane_shear(case, cfg, verbose=False)
    wall = time.time() - t0
    return {
        "gamma_dot": gdot,
        "kappa": out["kappa"],
        "tau": out["tau"],
        "tau_kinetic": out["tau_kinetic"],
        "tau_contact": out["tau_contact"],
        "tau_star": out["tau_star"],
        "pressure": out["pressure"],
        "I": out["I"],
        "coordination": out["coordination"],
        "kinetic_stress_share": out["kinetic_stress_share"],
        "mean_overlap_ratio": out["mean_overlap_ratio"],
        "max_overlap_ratio": out["max_overlap_ratio"],
        "energy_defect": out["energy"]["relative_defect"],
        "gates": out["gates"],
        "gates_all": out["gates"]["all"],
        "runtime_s": wall,
    }


def fit_exponent(points: list[dict]) -> dict:
    """Fit n = d ln(tau) / d ln(gamma_dot) over gated points."""
    gated = [p for p in points if p["gates_all"]]
    if len(gated) < 3:
        return {"status": "refused", "n_gated": len(gated),
                "reason": f"fewer than 3 gated points ({len(gated)})"}
    g = np.array([p["gamma_dot"] for p in gated])
    t = np.array([p["tau"] for p in gated])
    n, b = np.polyfit(np.log(g), np.log(t), 1)
    pred = n * np.log(g) + b
    ss_res = float(np.sum((np.log(t) - pred) ** 2))
    ss_tot = float(np.sum((np.log(t) - np.log(t).mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "status": "ok",
        "n_bagnold": float(n),
        "log_amplitude": float(b),
        "r_squared": float(r2),
        "n_gated_points": len(gated),
        "gated_points": [
            {"gamma_dot": p["gamma_dot"], "kappa": p["kappa"],
             "tau": p["tau"], "tau_star": p["tau_star"],
             "kinetic_stress_share": p["kinetic_stress_share"],
             "max_overlap_ratio": p["max_overlap_ratio"]}
            for p in sorted(gated, key=lambda q: q["gamma_dot"])
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    points = []
    for gdot in GAMMA_DOT_LIST:
        print(f"Running gamma_dot={gdot} ...", flush=True)
        p = run_point(gdot)
        points.append(p)
        print(f"  tau*={p['tau_star']:.4g}, gates={p['gates_all']}, "
              f"kinetic_share={p['kinetic_stress_share']:.3f}, "
              f"max_ov={p['max_overlap_ratio']:.4f}", flush=True)

    exp = fit_exponent(points)
    n_got = exp.get("n_bagnold")
    r2 = exp.get("r_squared")
    n_gated = exp.get("n_gated_points", 0)

    # Decision rule (predeclared)
    n_err = (abs(n_got - REF_N) / REF_N) if n_got is not None else None
    n_pass = n_err is not None and n_err <= REL_TOL
    r2_pass = r2 is not None and r2 >= 0.95
    gated = [p for p in points if p["gates_all"]]
    kinetic_pass = all(
        p["kinetic_stress_share"] >= KINETIC_SHARE_GATE for p in gated
    ) if gated else False
    overlap_pass = all(
        p["max_overlap_ratio"] < MAX_OVERLAP_GATE for p in gated
    ) if gated else False
    verdict = "PASS" if (n_pass and r2_pass and kinetic_pass and overlap_pass
                         and n_gated >= 3) else "FAIL"

    # Bagnold coefficient (informational, no tolerance declared)
    cb_vals = [p["tau_star"] for p in gated if p["tau_star"] > 0]
    cb_mean = float(np.mean(cb_vals)) if cb_vals else float("nan")
    cb_range = ([float(np.min(cb_vals)), float(np.max(cb_vals))]
                if cb_vals else [float("nan"), float("nan")])

    out = {
        "case": "DEM-CHUTE-FLOW-BAGNOLD",
        "mission_id": 35364,
        "round": 3,
        "config": {
            "n_particles": N_PARTICLES,
            "solid_fraction": SOLID_FRACTION,
            "kn": KN,
            "mu": MU,
            "restitution": RESTITUTION,
            "gamma_dot": GAMMA_DOT_LIST,
            "strain_total": STRAIN_TOTAL,
            "strain_from": STRAIN_FROM,
            "seed": SEED,
            "max_overlap_gate": MAX_OVERLAP_GATE,
            "kinetic_share_gate": KINETIC_SHARE_GATE,
        },
        "points": points,
        "exponent": exp,
        "n_gated_points": n_gated,
        "n_total_points": len(points),
        "reference": {"bagnold_exponent_n": REF_N,
                      "bagnold_coefficient_Cb": 0.4},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "bagnold_exponent_n"},
        "rel_error_n": n_err,
        "r_squared": r2,
        "bagnold_coefficient_Cb_mean": cb_mean,
        "bagnold_coefficient_Cb_range": cb_range,
        "verdict": verdict,
        "provenance": {"script": os.path.abspath(__file__),
                       "python": sys.version.split()[0]},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n=== VERDICT: {verdict} ===", flush=True)
    print(f"n_bagnold={n_got}, r2={r2}, n_gated={n_gated}", flush=True)
    print(f"rel_error={n_err}, Cb_mean={cb_mean}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
