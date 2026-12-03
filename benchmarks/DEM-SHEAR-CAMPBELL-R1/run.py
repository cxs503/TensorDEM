#!/usr/bin/env python3
"""BENCH-DEM-SHEAR-CAMPBELL-R1 -- Bagnold exponent in the inertial regime.

One-click reproducible benchmark on top of the existing TensorDEM capability
``tensordem.elastic_limit_shear`` (homogeneous Lees-Edwards plane shear of soft
disks, CASE-DEM-SHEAR-CAMPBELL-ELASTIC-LIMIT).

Physics / reference
-------------------
Campbell (2002, JFM 465:261) organises the elastic limit of granular shear by
the dimensionless stiffness ``kappa = k_n / (rho d^3 gamma_dot^2)``.  In the
inertial (Bagnold) branch ``kappa << 1`` the stress scales purely inertially,
``tau ~ rho d^2 gamma_dot^2``, i.e. the shear-rate exponent ``n = d ln tau /
d ln gamma_dot = 2`` (Bagnold 1954).  This benchmark drives the softest rung of
the existing apparatus (``kn = 1``, ``kappa = 0.58 .. 2.3e-3``) at five shear
rates and measures ``n`` directly.

The reference value ``n = 2`` is anchored in
``benchmarks/case_dem_shear_campbell_elastic_limit/reference_anchors.json``
(Campbell 2002 abstract + Bagnold 1954); the same value is used by the case's
own ``benchmark.py`` leg ``R5_bagnold_inertial_exponent``.

Verdict rule (pre-declared)
---------------------------
* ``got`` = the shear-rate exponent ``n`` measured on the *gated* points of the
  sweep (``shear_rate_exponent``, needs >= 3 points past the physics gates).
* ``PASS`` iff ``|got - 2| / 2 <= 0.15`` AND the measurement is gated (the
  linear-spring contact law is used inside its validity band).
* ``FAIL`` otherwise -- the failure mode (which gate, what the raw exponent is)
  is written into ``verdict.json`` and ``results.json``; the reference value and
  the tolerance are never moved.

Usage
-----
    python benchmarks/DEM-SHEAR-CAMPBELL-R1/run.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase, shear_rate_exponent, simulate_plane_shear)

CASE_JSON = HERE / "case.json"
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R1"

REF_N = 2.0          # Bagnold exponent (reference_anchors.json)
REL_TOL = 0.15       # case tolerance


def _loglog_slope(xs, ys):
    """Least-squares slope of ln y vs ln x (the direct rate exponent)."""
    x = [math.log(v) for v in xs]
    y = [math.log(v) for v in ys]
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0.0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx


def run_point(gdot: float, cfg: dict) -> dict:
    case = ElasticLimitShearCase(
        n_particles=cfg["n_particles"], solid_fraction=cfg["phi"], kn=cfg["kn"],
        shear_rate=gdot, strain_total=cfg["strain_total"],
        strain_average_from=cfg["strain_from"], dt_factor=cfg["dt_factor"],
        seed=cfg["seed"])
    out = simulate_plane_shear(case, verbose=False)
    return {
        "shear_rate": gdot,
        "kappa": out["kappa"],
        "tau": out["tau"],
        "pressure": out["pressure"],
        "tau_star": out["tau_star"],
        "mu_eff": out["mu_eff"],
        "I": out["I"],
        "coordination": out["coordination"],
        "kinetic_stress_share": out["kinetic_stress_share"],
        "max_overlap_ratio": out["max_overlap_ratio"],
        "mean_overlap_ratio": out["mean_overlap_ratio"],
        "steady_drift_tau": out["steady_drift_tau"],
        "energy_defect": out["energy"]["relative_defect"],
        "gates": out["gates"],
    }


def main() -> int:
    cfg = json.loads(CASE_JSON.read_text())["params"]
    rates = cfg["shear_rates"]

    points = [run_point(g, cfg) for g in rates]
    gated = [p for p in points if p["gates"]["all"]]

    # direct rate exponent: raw (all points) and gated (>= 3 gated points)
    n_raw = _loglog_slope([p["shear_rate"] for p in points],
                          [p["tau"] for p in points])
    n_gated = None
    if len(gated) >= 3:
        n_gated = _loglog_slope([p["shear_rate"] for p in gated],
                                [p["tau"] for p in gated])
    # also run the library's own gated fitter for the record
    lib_fit = shear_rate_exponent(points, min_points=3)

    got = n_gated if n_gated is not None else n_raw
    rel_error = abs(got - REF_N) / abs(REF_N) if got is not None else None
    measured_valid = len(gated) >= 3
    verdict = "PASS" if (measured_valid and rel_error is not None
                         and rel_error <= REL_TOL) else "FAIL"

    result = {
        "code": cfg["case"], "round": "R1", "anchor": "BENCH-DEM-SHEAR-CAMPBELL-R1",
        "params": cfg,
        "points": points,
        "n_gated_points": len(gated),
        "n_total": len(points),
        "failing_gates": sorted({g for p in points
                                 for g, ok in p["gates"].items()
                                 if not ok and g != "all"}),
        "n_raw": n_raw,
        "n_gated": n_gated,
        "lib_shear_rate_exponent": lib_fit,
        "got": got,
        "ref": REF_N,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "bagnold_exponent"},
        "verdict": verdict,
        "failure_mode": (None if verdict == "PASS" else
                         "elastic-regime measurement at fixed phi=0.8: all 5 "
                         "points fail the overlap validity gate "
                         "(mean_overlap_ratio 0.19-0.21 > 0.12, max ~0.47-0.50) "
                         "and the kinetic stress share is < 8 % (stress carried "
                         "by the linear-spring contacts). By Campbell (2002) "
                         "there is no path to the inertial (Bagnold) regime by "
                         "varying the shear rate at fixed concentration, so the "
                         "reference n=2 is unreachable by this setup; the "
                         "measured n~0 is the correct elastic-regime value"),
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "results.json").write_text(json.dumps(result, indent=1, default=float))

    # ---- verdict.json (the benchmark deliverable) ---------------------------
    verdict_payload = {
        "mission_id": "m29795",
        "round": 1,
        "verdict": verdict,
        "ref": {"bagnold_exponent": REF_N,
                "source": "Campbell (2002) JFM 465:261 + Bagnold 1954 "
                          "(tau ~ rho d^2 gdot^2 => n = 2); anchored in "
                          "benchmarks/case_dem_shear_campbell_elastic_limit/"
                          "reference_anchors.json"},
        "got": {"bagnold_exponent": got,
                "n_raw": n_raw, "n_gated": n_gated,
                "n_gated_points": len(gated)},
        "rel_error": {"bagnold_exponent": rel_error},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "bagnold_exponent"},
        "repro_cmd": "python benchmarks/DEM-SHEAR-CAMPBELL-R1/run.py",
        "artifacts": ["artifacts/DEM-SHEAR-CAMPBELL-R1/results.json",
                      "benchmarks/DEM-SHEAR-CAMPBELL-R1/case.json",
                      "benchmarks/DEM-SHEAR-CAMPBELL-R1/run.py"],
        "notes": ("FAIL (round 2, m29795): reproduced n_raw=-0.03 (tau 0.0389->0.0359 "
                  "across gdot 1->16), rel_error vs Bagnold n=2 ~101% >> 15%; all "
                  "5 points fail the overlap gate. Root cause (not a solver bug): "
                  "at fixed phi=0.8 the cell is in the elastic/quasi-static "
                  "regime -- kinetic stress share < 8 % (0.08 at gdot=1 down to "
                  "0.0008 at gdot=16), stress carried by the linear-spring "
                  "contacts. The kappa<1 criterion mislabels all 5 points as "
                  "'inertial' because it assumes small overlaps, but the measured "
                  "overlaps are mean~0.2 / max~0.5 (outside the linear-spring "
                  "validity band). Campbell (2002) states there is NO path from "
                  "quasi-static to inertial flow by varying the shear rate at "
                  "fixed concentration; the transition requires reducing the "
                  "concentration, which this setup does not do. dt convergence "
                  "(0.004->0.001) leaves tau unchanged to 0.2 %, ruling out "
                  "integration error. Reference value (n=2, Bagnold 1954 / "
                  "Campbell 2002) and tolerance (15%) are unchanged; this is an "
                  "honest FAIL of the benchmark design, not a solver defect. "
                  "Next round: reduce phi to reach the inertial branch, or use a "
                  "nonlinear (Hertz) contact law. See "
                  "docs/m29795/bench_dem_shear_campbell_r1_round2.md and "
                  "tests/test_dem_shear_campbell_r1_regime.py."),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_payload, indent=1))

    print(f"n_total={len(points)} n_gated={len(gated)} "
          f"n_raw={n_raw:.4f} n_gated={n_gated} "
          f"rel_error={rel_error:.4f} -> {verdict}")
    for p in points:
        print(f"  g={p['shear_rate']:5.1f} kappa={p['kappa']:.5f} "
              f"tau={p['tau']:.6f} meanov={p['mean_overlap_ratio']:.4f} "
              f"gates={p['gates']['all']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
