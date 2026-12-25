#!/usr/bin/env python
"""DEM-CHUTE-FLOW-BAGNOLD -- Bagnold scaling in dense chute flow.

Two-stage, one-command-per-stage reproduction (each stage is a short local
run, well under any wall-clock limit)::

    # stage 1: one inclination angle at a time (5 short runs)
    PYTHONPATH=src python benchmarks/DEM-CHUTE-FLOW-BAGNOLD/run.py \
        --theta 70 --out benchmarks/DEM-CHUTE-FLOW-BAGNOLD/runs/theta70.json
    ... (75, 80, 85, 90) ...

    # stage 2: combine the per-angle files into the final results + global fit
    PYTHONPATH=src python benchmarks/DEM-CHUTE-FLOW-BAGNOLD/run.py \
        --combine --out benchmarks/DEM-CHUTE-FLOW-BAGNOLD/results.json

Reuses the repo's validated 3-D chute-flow capability
(:mod:`tensordem.inclined_plane`, Silbert et al. 2001 Model L3).  For each
inclination angle the run measures the steady depth-averaged velocity ``U``
and flow depth ``H``, forms the base stress ``tau_b = rho_bulk*g*H*sin(theta)``
(force balance) and the depth-averaged shear rate ``gamma_dot = U/H``; a
log-log fit of ``tau_b`` vs ``gamma_dot`` over the sweep yields the Bagnold
exponent ``n = d ln(tau_b)/d ln(gamma_dot)`` (target 2).  The local rheology
exponent ``tau_xy ~ |dvx/dy|^n`` (``fit_stress_rate_exponent``) is reported as
a supporting quantity.  All numbers in the output are read from the
simulation -- nothing is typed by hand.

Round 5: Reduced HEIGHT from 5d to 3d and increased angles to 70-90 deg to
reach Bagnold inertial regime (gamma_dot > 10/s per Silbert 2001 Fig 4).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from tensordem.inclined_plane import (  # noqa: E402
    InclinedPlaneCase,
    simulate_chute,
)

# spec sweep -- reduced height and increased angles to reach inertial regime
# Silbert 2001 Fig 4: n->2 at gamma_dot > 10/s; H=3d gives thinner faster flow
THETA_DEG = [70.0, 75.0, 80.0, 85.0, 90.0]
# dense chute configuration (repo-validated, Silbert Model L3)
# Reduced HEIGHT from 5d to 3d to increase shear rate
HEIGHT = 3.0
LX = 12.0
LZ = 6.0
KN = 2.0e4
MU = 0.5
REST = 0.88
T_END = 100.0
STEADY_FRAC = 0.4
SAMPLE_EVERY = 20
SEED = 20010513
RUNS = os.path.join(HERE, "runs")


def run_one(theta: float) -> dict:
    case = InclinedPlaneCase(theta_deg=theta, height=HEIGHT, lx=LX, lz=LZ,
                             kn=KN, mu=MU, restitution=REST, seed=SEED)
    t0 = time.time()
    res = simulate_chute(case, t_end=T_END, steady_frac=STEADY_FRAC,
                         sample_every=SAMPLE_EVERY, verbose=False)
    wall = time.time() - t0
    m = res["metrics"]
    fits = res["fits"]
    # depth-averaged velocity and flow depth (dimensionless, d=m=g=1)
    U = float(m["vx_mean_steady"])
    H = float(fits.get("h", float("nan")))
    y_surf = float(fits.get("y_surface", float("nan")))
    # bulk density from the steady packing fraction (particle mass = 1,
    # particle volume vp = 4/3 pi r^3 with r = 0.5)
    vp = 4.0 / 3.0 * math.pi * 0.5 ** 3
    phi_arr = np.asarray(res["profiles"]["phi"], dtype=float)
    phi_bulk = float(np.nanpercentile(phi_arr, 75))
    rho_bulk = phi_bulk / vp
    g = 1.0
    th = math.radians(theta)
    tau_b = rho_bulk * g * H * math.sin(th)
    gamma_dot = U / H
    Cb = (tau_b / (rho_bulk * 1.0 ** 2 * gamma_dot ** 2)
          if gamma_dot > 0 else float("nan"))
    return {
        "theta_deg": theta,
        "flowing": bool(m["flowing"]),
        "U": U,
        "H": H,
        "y_surface": y_surf,
        "phi_bulk": phi_bulk,
        "rho_bulk": rho_bulk,
        "tau_b": tau_b,
        "gamma_dot": gamma_dot,
        "Cb": Cb,
        "n_local": float(fits.get("stress_rate", {}).get("n", float("nan"))),
        "n_local_r2": float(fits.get("stress_rate", {}).get("r2", float("nan"))),
        "p_profile": float(fits.get("p", float("nan"))),
        "ke_steady": float(m["ke_steady"]),
        "wall_seconds": wall,
        "steps": int(res["steps"]),
    }


def fit_global(points: list[dict]) -> dict:
    pts = [p for p in points if p["flowing"] and p["gamma_dot"] > 0
           and math.isfinite(p["tau_b"]) and p["tau_b"] > 0]
    if len(pts) < 3:
        return {"n_global": float("nan"), "n_points": len(pts),
                "note": "insufficient flowing points"}
    lg = np.log([p["gamma_dot"] for p in pts])
    lt = np.log([p["tau_b"] for p in pts])
    a, b = np.polyfit(lg, lt, 1)
    pred = a * lg + b
    var = float(((lt - lt.mean()) ** 2).sum())
    r2 = float(1.0 - ((lt - pred) ** 2).sum() / var) if var > 0 else float("nan")
    return {"n_global": float(a), "log_amplitude": float(b),
            "n_points": len(pts), "r2": r2,
            "theta_used": [p["theta_deg"] for p in pts]}


def combine(out_path: str) -> dict:
    points = []
    for path in sorted(glob.glob(os.path.join(RUNS, "theta*.json"))):
        with open(path) as fh:
            points.append(json.load(fh))
    points.sort(key=lambda p: p["theta_deg"])
    gfit = fit_global(points)
    out = {
        "case": "DEM-CHUTE-FLOW-BAGNOLD",
        "mission_id": 35186,
        "round": 5,
        "config": {"height_d": HEIGHT, "lx_d": LX, "lz_d": LZ, "kn": KN,
                   "mu": MU, "restitution": REST, "t_end": T_END,
                   "steady_frac": STEADY_FRAC, "seed": SEED,
                   "n_mobile": int(HEIGHT * LX * LZ),
                   "theta_deg": THETA_DEG},
        "points": points,
        "global_fit": gfit,
        "reference": {"bagnold_exponent_n": 2.0,
                      "bagnold_coefficient_Cb": 0.4},
        "tolerance": {"rel_tol": 0.15, "quantity": "bagnold_exponent_n"},
        "provenance": {"script": os.path.abspath(__file__),
                       "python": sys.version.split()[0]},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, default=None,
                    help="run a single inclination angle")
    ap.add_argument("--combine", action="store_true",
                    help="combine per-angle runs/ files into results.json")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    if args.combine:
        out = combine(args.out)
        print("=== GLOBAL FIT ===", flush=True)
        print(json.dumps(out["global_fit"], indent=1), flush=True)
        return 0

    if args.theta is None:
        ap.error("provide --theta <deg> or --combine")
    p = run_one(args.theta)
    os.makedirs(RUNS, exist_ok=True)
    out_path = os.path.join(RUNS, f"theta{args.theta:g}.json")
    with open(out_path, "w") as fh:
        json.dump(p, fh, indent=1)
    print(json.dumps({k: p[k] for k in
                      ("theta_deg", "flowing", "U", "H", "tau_b",
                       "gamma_dot", "Cb", "n_local", "wall_seconds")},
                     indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
