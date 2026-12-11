#!/usr/bin/env python3
"""DEM-PLANE-SHEAR-MUI-FIT benchmark run for m31369.

2-D disk plane-shear cell: measure bulk friction ``mu_bulk`` and inertial
number ``I_bulk`` at 4 target ``I`` values, fit the linear law
``mu = mu_min + b*I`` to the **measured** ``(I_bulk, mu_bulk)`` points
(restricted to ``I_bulk < 0.2``, the linear regime per the da Cruz saturation
caveat), and compare the fitted ``(mu_min, b)`` to the da Cruz et al. 2005
2-D values ``(0.22, 1.0)``.

Design (per the m30633 failure-mode note):
  (a) enlarges the system 4x (n_particles=800, width=0.4) so the servo can
      build pressure to the 1000 Pa target;
  (b) fits to the MEASURED ``I_bulk`` instead of the target;
  (c) restricts to the linear regime (``I_bulk < 0.2``).

The reference constants are provenance-verified (sentence-bound) in
``benchmarks/plane_shear_mu_i/reference_2d.py``; the fit is the weighted OLS
of that module (``fit_linear``), so no fitting knob is re-implemented here.

Usage::

    PYTHONPATH=src python benchmarks/DEM-PLANE-SHEAR-MUI-FIT/run.py \
        --out artifacts/DEM-PLANE-SHEAR-MUI-FIT/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
SHEAR_DIR = BENCH_DIR.parent / "plane_shear_mu_i"

for _p in (str(REPO / "src"), str(SHEAR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from plane_shear_2d import PlaneShear2DCase, simulate  # noqa: E402
from reference_2d import (  # noqa: E402
    MU_MIN_2D, B_2D, SATURATION_I, fit_linear, verify_provenance,
)

# --------------------------------------------------------------------------- #
# Case parameters (from the machine-inserted spec)
# --------------------------------------------------------------------------- #
I_RANGE = [0.01, 0.05, 0.1, 0.15]
SEED = 20261112
N_PARTICLES = 800
RADIUS = 0.005
WIDTH = 0.40
# Cell sized for 800 free disks at the seed area fraction (phi ~ 0.78):
#   disk_area = 800 * pi * r^2 = 0.06283
#   h_eff = disk_area / (phi * W) = 0.2014  ->  gap = h_eff + 2r = 0.2114
GAP = 0.21
NORMAL_STRESS = 1000.0
DENSITY = 2500.0
KN = 1.0e5
KT_RATIO = 0.5
ZETA = 0.2
MU_P = 0.4
MU_ROLLING = 0.0
POLYDISPERSITY = 0.25
# Protocol budget (physical time in d/sqrt(P/rho) units; the servo needs
# enough units to close the gap from the seed phi to the P-bearing state).
SETTLE_TIME_UNITS = 60.0
SHEAR_SETTLE_STRAIN = 0.2
STRAIN_MEASURE = 0.3
SAMPLE_EVERY = 20


def run_point(I_target: float) -> dict:
    """Run one plane-shear point and return the measured ordinates."""
    case = PlaneShear2DCase(
        I_target=I_target, seed=SEED, n_particles=N_PARTICLES,
        radius=RADIUS, width=WIDTH, gap=GAP,
        normal_stress=NORMAL_STRESS, density=DENSITY,
        kn=KN, kt_ratio=KT_RATIO, zeta=ZETA,
        mu_p=MU_P, mu_rolling=MU_ROLLING,
        settle_time_units=SETTLE_TIME_UNITS,
        shear_settle_strain=SHEAR_SETTLE_STRAIN,
        strain_measure=STRAIN_MEASURE, sample_every=SAMPLE_EVERY,
        init_mode="random", polydispersity=POLYDISPERSITY,
        wall_translate=True,
    )
    out = simulate(case, progress=True)
    return {
        "I_target": I_target,
        "I_bulk": out["I_bulk"],
        "mu_bulk": out["mu_bulk"],
        "p_bulk": out["p_bulk"],
        "p_wall": out["p_wall"],
        "phi_gap": out["phi_gap"],
        "sigma_yy_over_P": out["sigma_yy_over_P"],
        "mu_bulk_sd": out["mu_bulk_sd"],
        "I_bulk_sd": out["I_bulk_sd"],
        "duration_s": out["duration_s"],
        "settle_steps": out["settle_steps"],
        "measure_samples": out["measure_samples"],
        "n_free": out["n_free"],
        "n_wall_per_row": out["n_wall_per_row"],
        "dt": out["dt"],
        "drift_z_mu_bulk": out.get("drift_z_mu_bulk"),
    }


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help="path to write results.json (default: bench dir)")
    ap.add_argument("--settle-units", type=float, default=SETTLE_TIME_UNITS,
                    help="override the compaction budget (d/sqrt(P/rho) units)")
    args = ap.parse_args(argv)

    prov = verify_provenance()
    print(f"Provenance: {prov.digest}  (source: {prov.source})")
    print(f"Reference: mu_min={MU_MIN_2D}, b={B_2D}, "
          f"saturation I>={SATURATION_I}")

    settle_units = args.settle_units
    points = []
    for I_target in I_RANGE:
        print(f"\n=== I_target={I_target} (settle={settle_units} units) ===",
              flush=True)
        pt = run_point(I_target)
        points.append(pt)
        print(f"  I_bulk={pt['I_bulk']:.4f}  mu_bulk={pt['mu_bulk']:.4f}  "
              f"p_bulk={pt['p_bulk']:.1f} Pa  phi_gap={pt['phi_gap']:.4f}  "
              f"({pt['duration_s']:.0f}s)", flush=True)

    # --- fit to the MEASURED points, restricted to the linear regime --------
    fit_pts = [p for p in points if p["I_bulk"] < SATURATION_I]
    fit = None
    if len(fit_pts) >= 2:
        fit = fit_linear([p["I_bulk"] for p in fit_pts],
                         [p["mu_bulk"] for p in fit_pts])
    else:
        fit = {"intercept": float("nan"), "slope": float("nan"),
               "intercept_se": float("nan"), "slope_se": float("nan"),
               "n": len(fit_pts), "chi2": float("nan")}

    # --- gates --------------------------------------------------------------
    # primary: fitted slope b within rel_tol of 1.0
    # secondary: fitted intercept mu_min within 0.1 (absolute) of 0.22
    slope_ok = (np.isfinite(fit["slope"])
                and abs(fit["slope"] - B_2D) / B_2D <= 0.1)
    intercept_ok = (np.isfinite(fit["intercept"])
                    and abs(fit["intercept"] - MU_MIN_2D) <= 0.1)
    n_pts_ok = len(fit_pts) >= 2
    verdict = "PASS" if (slope_ok and intercept_ok and n_pts_ok) else "FAIL"

    print("\n=== FIT ===")
    print(f"  points in linear regime (I_bulk<{SATURATION_I}): "
          f"{len(fit_pts)}/{len(points)}")
    for p in fit_pts:
        print(f"    (I_bulk={p['I_bulk']:.4f}, mu_bulk={p['mu_bulk']:.4f})")
    print(f"  fitted: mu_min={fit['intercept']:.4f} "
          f"(se={fit['intercept_se']:.4f}), "
          f"b={fit['slope']:.4f} (se={fit['slope_se']:.4f}), n={fit['n']}")
    print(f"  vs ref: mu_min={MU_MIN_2D}, b={B_2D}")
    print(f"  slope gate (|b-1|/1<=0.1): {slope_ok}")
    print(f"  intercept gate (|mu_min-0.22|<=0.1): {intercept_ok}")
    print(f"  VERDICT: {verdict}")

    # --- write results ------------------------------------------------------
    out_path = Path(args.out) if args.out else BENCH_DIR / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "mission_id": "m31391",
        "code": "DEM-PLANE-SHEAR-MUI-FIT",
        "settle_units": settle_units,
        "points": points,
        "fit_points": [{"I_bulk": p["I_bulk"], "mu_bulk": p["mu_bulk"]}
                       for p in fit_pts],
        "fit": fit,
        "verdict": verdict,
    }
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults: {out_path}")

    # --- verdict ------------------------------------------------------------
    verdict_path = BENCH_DIR / "verdict.json"
    verdict_data = {
        "mission_id": "m31391",
        "round": 2,
        "verdict": verdict,
        "ref": {
            "mu_min_2d": MU_MIN_2D,
            "b_2d": B_2D,
            "source": "da Cruz et al. 2005 Phys. Rev. E 72:021309 "
                      "Eqs. (13)-(14); provenance-verified in "
                      "benchmarks/plane_shear_mu_i/reference_2d.py",
        },
        "got": {
            "fit": fit,
            "points": {str(p["I_target"]): {
                "I_bulk": p["I_bulk"], "mu_bulk": p["mu_bulk"],
                "p_bulk": p["p_bulk"], "phi_gap": p["phi_gap"],
                "duration_s": p["duration_s"]}
                for p in points},
        },
        "rel_error": {
            "fitted_slope_b": (abs(fit["slope"] - B_2D) / B_2D
                               if np.isfinite(fit["slope"]) else None),
            "fitted_intercept_mu_min": (abs(fit["intercept"] - MU_MIN_2D)
                                        if np.isfinite(fit["intercept"])
                                        else None),
        },
        "tolerance": {
            "rel_tol": 0.1,
            "quantity": "fitted_slope_b",
            "intercept_rule": "fitted mu_min within 0.1 (absolute) of 0.22",
            "linear_regime": f"I_bulk < {SATURATION_I}",
        },
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-PLANE-SHEAR-MUI-FIT/run.py "
                      "--out artifacts/DEM-PLANE-SHEAR-MUI-FIT/results.json"),
        "artifacts": [str(out_path), str(verdict_path)],
        "notes": (f"Provenance: {prov.digest} ({prov.source}). "
                  f"Fit uses {len(fit_pts)}/{len(points)} measured points "
                  f"with I_bulk < {SATURATION_I} (linear regime). "
                  f"settle_units={settle_units}."),
    }
    verdict_path.write_text(json.dumps(verdict_data, indent=2))
    print(f"Verdict: {verdict_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
