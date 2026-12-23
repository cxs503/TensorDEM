#!/usr/bin/env python3
"""CASE-DEM-SHEAR-CAMPBELL-R4-PLATEAU: Bagnold coefficient-constancy (tau* plateau).

Verifies that, in the inertial branch at reduced concentration (phi = 0.05), the
dimensionless shear stress

    tau* = tau / (rho d^2 gdot^2)

is a *plateau* (independent of gdot) across a gdot sweep -- the Bagnold (1954)
coefficient-constancy check.  The correctness criterion is plateau flatness:

    max |tau* - mean(tau*)| / mean(tau*)  <  0.15

evaluated over the points that pass BOTH physics gates:
    * overlap gate:  max_overlap_ratio < 0.05   (linear-spring validity band)
    * kinetic gate:  kinetic_stress_share >= 0.5 (inertial = collision-borne)

The plateau *coefficient* (the mean tau*) is reported as a measured value only:
Campbell (2002) JFM 465:261 tables are WITHHELD (no OA copy), so no reference
coefficient is fabricated.  The reference is the *flatness* (constancy), per
Bagnold (1954) Sec. 5.

Apparatus: homogeneous Lees-Edwards plane shear of soft disks
(``tensordem.elastic_limit_shear.simulate_plane_shear``), the same device as
R1 / R1B / R3.  No new solver code is introduced.

Usage
-----
    python benchmarks/DEM-SHEAR-CAMPBELL-R4-PLATEAU/run.py \
        --out artifacts/DEM-SHEAR-CAMPBELL-R4-PLATEAU/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (
    ElasticLimitShearCase,
    ElasticLimitShearError,
    simulate_plane_shear,
)

CASE_CODE = "DEM-SHEAR-CAMPBELL-R4-PLATEAU"


def _jsonable(obj):
    """Drop non-finite / non-serialisable values; keep numbers and flags."""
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


def _gate_value(spec: str) -> float:
    """Parse a numeric gate out of a spec string like '< 0.05' or '>= 0.5'."""
    num = spec.replace("<", " ").replace(">", " ").replace("=", " ").split()
    return float(num[-1])


def build_case(params: dict, gdot: float) -> ElasticLimitShearCase:
    app = params.get("apparatus", {})
    return ElasticLimitShearCase(
        n_particles=params["n_particles"],
        solid_fraction=params["phi"],
        kn=params["k_n"],
        shear_rate=gdot,
        size_ratio=app.get("size_ratio", 1.4),
        restitution=app.get("restitution", 0.7),
        friction=params["mu"],
        density=app.get("density", 1.0),
        small_diameter=app.get("small_diameter", 1.0),
        strain_total=app.get("strain_total", 1.4),
        strain_average_from=app.get("strain_from", 0.7),
        dt_factor=app.get("dt_factor", 0.004),
        seed=params["seed"],
        allow_dilute=app.get("allow_dilute", True),
    )


def run_point(params: dict, gdot: float) -> dict:
    """Run one shear point; return a record with the R4 gates applied."""
    t0 = time.time()
    case = build_case(params, gdot)
    res = simulate_plane_shear(case, verbose=False)
    elapsed = time.time() - t0

    max_overlap = float(res.get("max_overlap_ratio") or 0.0)
    kinetic = float(res.get("kinetic_stress_share") or 0.0)
    tau_star = float(res.get("tau_star") or 0.0)
    tau = float(res.get("tau") or 0.0)

    return {
        "gamma_dot": gdot,
        "kappa": float(res.get("kappa") or 0.0),
        "tau": tau,
        "tau_star": tau_star,
        "pressure": float(res.get("pressure") or 0.0),
        "mu_eff": res.get("mu_eff"),
        "coordination": res.get("coordination"),
        "max_overlap_ratio": max_overlap,
        "mean_overlap_ratio": res.get("mean_overlap_ratio"),
        "kinetic_stress_share": kinetic,
        "steady_drift_tau": res.get("steady_drift_tau"),
        "solver_gates": res.get("gates"),
        "runtime_s": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DEM-SHEAR-CAMPBELL-R4-PLATEAU")
    parser.add_argument("--out", type=str,
                        default="artifacts/DEM-SHEAR-CAMPBELL-R4-PLATEAU/results.json")
    parser.add_argument("--phi-override", type=float, default=None,
                        help="DIAGNOSTIC ONLY: run at a different solid_fraction "
                             "(used to probe the closest allowed dilute phi when the "
                             "specified phi is rejected by the solver).")
    args = parser.parse_args()

    with open(HERE / "case.json") as f:
        cfg = json.load(f)
    params = dict(cfg["params"])
    tol = cfg["tolerance"]
    ref = cfg["ref"][0]

    if args.phi_override is not None:
        params["phi"] = args.phi_override

    gamma_dots = params["gamma_dot"]
    overlap_gate = _gate_value(params["overlap_gate"])      # < 0.05
    kinetic_gate = _gate_value(params["kinetic_share_gate"])  # >= 0.5
    plateau_tol = tol["rel_tol"]                            # 0.15

    print(f"Running {CASE_CODE}")
    print(f"  phi={params['phi']}, kn={params['k_n']}, n={params['n_particles']}, "
          f"seed={params['seed']}")
    print(f"  gamma_dot={gamma_dots}")
    print(f"  gates: overlap < {overlap_gate}, kinetic >= {kinetic_gate}, "
          f"plateau flatness < {plateau_tol}")

    points = []
    construct_error = None
    for gdot in gamma_dots:
        print(f"  gdot={gdot:<5} ...", end=" ", flush=True)
        try:
            rec = run_point(params, gdot)
        except ElasticLimitShearError as exc:
            construct_error = str(exc)
            print(f"REJECTED: {exc}")
            # the floor is phi-only: every gdot is rejected identically -> stop
            break
        points.append(rec)
        print(f"tau*={rec['tau_star']:.5g} overlap={rec['max_overlap_ratio']:.4f} "
              f"kinetic={rec['kinetic_stress_share']:.3f} "
              f"({rec['runtime_s']:.1f}s)")

    # ---- gates + plateau criterion -----------------------------------------
    gated = [p for p in points
             if p["max_overlap_ratio"] < overlap_gate
             and p["kinetic_stress_share"] >= kinetic_gate]

    verdict = "FAIL"
    flatness = None
    mean_tau_star = None
    notes = ""
    fail_stage = None

    if construct_error is not None:
        fail_stage = "case_construction"
        verdict = "FAIL"
        notes = (f"Solver rejected the specified bed: {construct_error}. "
                 f"The R4 spec fixes phi={params['phi']} (dilute, inertial branch); "
                 f"the current elastic_limit_shear floor (0.20 dilute / 0.30 confined) "
                 f"blocks it. No physics point could be produced.")
    elif len(gated) < 2:
        fail_stage = "insufficient_gated_points"
        verdict = "FAIL"
        notes = (f"Only {len(gated)}/{len(points)} points passed both physics gates "
                 f"(overlap<{overlap_gate}, kinetic>={kinetic_gate}); need >=2 to "
                 f"evaluate the plateau.")
    else:
        tau_stars = np.array([p["tau_star"] for p in gated], dtype=float)
        valid = np.isfinite(tau_stars) & (tau_stars > 0)
        if valid.sum() < 2:
            fail_stage = "insufficient_valid_points"
            notes = "Fewer than 2 finite positive tau* among gated points."
        else:
            ts = tau_stars[valid]
            mean_ts = float(np.mean(ts))
            flatness = float(np.max(np.abs(ts - mean_ts)) / mean_ts)
            mean_tau_star = mean_ts
            if flatness < plateau_tol:
                verdict = "PASS"
                notes = (f"tau* plateau is flat: max|tau*-mean|/mean = {flatness:.4f} "
                         f"< {plateau_tol} over {len(ts)} gated points "
                         f"(gdot {gated[0]['gamma_dot']}..{gated[-1]['gamma_dot']}). "
                         f"Measured plateau coefficient tau* = {mean_ts:.5g} "
                         f"(reported as measured; Campbell tables WITHHELD).")
            else:
                fail_stage = "plateau_not_flat"
                notes = (f"tau* is NOT a plateau: max|tau*-mean|/mean = {flatness:.4f} "
                         f">= {plateau_tol} over {len(ts)} gated points. The "
                         f"coefficient drifts with gdot (transition / elastic-inertial "
                         f"regime, not the Bagnold inertial plateau).")

    # ---- write results ------------------------------------------------------
    outdir = Path(args.out)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "case": CASE_CODE,
        "phi": params["phi"],
        "phi_override": args.phi_override,
        "params": params,
        "points": points,
        "gated_points": gated,
        "gates": {
            "overlap": f"< {overlap_gate}",
            "kinetic": f">= {kinetic_gate}",
            "n_gated": len(gated),
            "n_points": len(points),
        },
        "plateau": {
            "criterion": "max |tau* - mean| / mean < 0.15",
            "flatness": flatness,
            "mean_tau_star": mean_tau_star,
            "tolerance": plateau_tol,
            "verdict": verdict,
            "fail_stage": fail_stage,
            "notes": notes,
        },
        "construct_error": construct_error,
    }
    with open(outdir, "w") as f:
        json.dump(_jsonable(output), f, indent=2)

    print(f"\nGated points: {len(gated)}/{len(points)}")
    print(f"Plateau flatness: {flatness}")
    print(f"Verdict: {verdict}")
    print(f"Notes: {notes}")
    print(f"Results written to {outdir}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
