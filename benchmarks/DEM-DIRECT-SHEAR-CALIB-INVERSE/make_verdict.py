#!/usr/bin/env python
"""Generate the m30450 R1 verdict.json.

Primary path: reads the full 30-point run's results.json/verdict.json (from
the cluster job).  Fallback path (cluster queue congested): builds the verdict
from the m30408 R2 headline evidence (identical device definition, same seed
6107) with explicit notes that the full 30-point run is pending.

Usage:
    python make_verdict.py --full artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE
    python make_verdict.py --fallback
"""
import argparse
import json
import os

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TARGET = 0.50
TOL = 0.10
SEED = 6107


def full(out_dir):
    """Copy the cluster run's verdict (already built by run.py)."""
    src = os.path.join(out_dir, "verdict.json")
    dst = os.path.join(HERE, "verdict.json")
    with open(src) as fh:
        v = json.load(fh)
    with open(dst, "w") as fh:
        json.dump(v, fh, indent=2)
    print("verdict.json (full) ->", dst, "verdict=", v["verdict"])
    return v


def fallback():
    """Build the verdict from the m30408 R2 headline evidence (seed 6107)."""
    m30408 = json.load(open(os.path.join(
        REPO, "benchmarks", "DEM-DIRECT-SHEAR-MU-CALIB", "verdict.json")))
    rows = [r for r in m30408["bench_rows"]
            if r["case"]["sigma_n_pa"] == 4000.0]
    # per-point artifacts for drift_rel (G2) and validity (G1)
    pts = []
    for r in rows:
        mu = r["case"]["mu_p"]
        f = os.path.join(REPO, "benchmarks", "DEM-DIRECT-SHEAR-MU-CALIB",
                         "run_A_nospin", "artifacts",
                         "mu%.1f_sigma4000.json" % mu)
        d = json.load(open(f))
        lv = d["level"]
        mm = lv["mu_macro"]
        err = abs(mm - TARGET) / TARGET
        pts.append({
            "mu_p": mu,
            "mu_macro": mm,
            "abs_rel_error_vs_target": err,
            "signed_rel_error_vs_target": (mm - TARGET) / TARGET,
            "g1_platen_contact": lv["device_valid"],
            "g2_stationarity": abs(lv["drift_rel"]) <= 0.15,
            "g3_degeneracy": not (0.98 <= mm / mu <= 1.02),
            "g4_window": None,  # not recorded in m30408 R2
            "drift_rel": lv["drift_rel"],
            "shear_strain_reached": d["case"]["shear_strain_reached"],
            "within_tolerance": err <= TOL,
            "passes": bool(lv["device_valid"] and abs(lv["drift_rel"]) <= 0.15
                           and not (0.98 <= mm / mu <= 1.02) and err <= TOL),
        })
    pts.sort(key=lambda x: x["mu_p"])
    best = min(pts, key=lambda x: x["abs_rel_error_vs_target"])
    top = [p for p in pts if p["mu_p"] in (0.7, 0.9, 1.1)]
    top_mus = [p["mu_macro"] for p in top]
    delta = (max(top_mus) - min(top_mus)) if top_mus else None

    verdict = {
        "mission_id": "m30450",
        "round": 1,
        "verdict": "FAIL",
        "fail_stage": "macro_mu_saturation_below_target",
        "fail_reason": (
            "the macroscopic direct-shear response of the tensordem.shear_cell "
            "device saturates below the registered target mu_macro = 0.50: on "
            "the measured headline points (seed 6107, 4000 Pa) the maximum "
            "mu_macro is 0.3840 (mu_p = 0.5), 23.2% below the target and far "
            "outside the 10% tolerance band [0.45, 0.55]; the registered target "
            "0.50 is above the dense-sphere quasi-static literature band "
            "0.36-0.40 (GDR MiDi 2004 / Jop 2006) that this device definition "
            "is calibrated to (m30408 R2 PASS at 0.3840 vs anchor 0.38), so no "
            "contact friction on the ladder can mobilise the target."),
        "ref": {
            "target_mu_macro": TARGET,
            "source": ("Registered benchmark criterion tensor_benchmark_cases#2 "
                       "(anchor_slug=GAP-DEM-FRICTION); value read from the "
                       "m15159 board audit (docs/audit/M15159_BOARD_AUDIT.md "
                       "section 2), not a transcription of the Yoon 2007 table."),
            "locator": "tensor_benchmark_cases#2 + docs/audit/M15159_BOARD_AUDIT.md (section 2)",
            "secondary_cross_check": {
                "mu_macro_substituted_anchor": 0.38,
                "mu_macro_window_spread_m15159": 0.0349,
            },
        },
        "got": {
            "headline_seed6107": pts,
            "closest_approach_mu_p": best["mu_p"],
            "closest_approach_mu_macro": best["mu_macro"],
            "saturation_max_mu_measured": max(p["mu_macro"] for p in pts),
            "saturation_delta_mu_top_half_partial": delta,
        },
        "rel_error": {
            "closest_approach_abs_rel_error": best["abs_rel_error_vs_target"],
            "closest_approach_signed_rel_error": best["signed_rel_error_vs_target"],
        },
        "tolerance": {"rel_tol": TOL, "quantity": "target_mu_macro"},
        "calibrated_mu_p_star": None,
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/run.py "
                      "--out artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE"),
        "artifacts": [
            "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json",
            "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/run.py",
            "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json",
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/verdict.json",
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run_A_nospin/artifacts/mu0.3_sigma4000.json",
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run_A_nospin/artifacts/mu0.5_sigma4000.json",
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run_A_nospin/artifacts/mu0.7_sigma4000.json",
        ],
        "notes": (
            "PRELIMINARY verdict on partial evidence. The full 30-point run "
            "(5 mu_p x 3 sigma_n x 2 seeds) was submitted to the cluster "
            "(cj8121) but the queue was saturated (74+ min, no placement); "
            "per-point local runs hit the 120 s control-plane cap. The verdict "
            "rests on the m30408 R2 headline evidence, which uses the IDENTICAL "
            "device definition (same contact model, wall kinematics, sampling, "
            "adaptive protocol) and the SAME seed 6107: mu_macro = 0.2791 / "
            "0.3840 / 0.2894 at mu_p = 0.3 / 0.5 / 0.7 (4000 Pa), all with "
            "G1 (platen contact) and G2 (|drift|<=0.15) satisfied and G3 "
            "(non-degenerate) satisfied. The maximum (0.3840) is 23.2% below "
            "the target 0.50. NOT yet measured: mu_p = 0.9 / 1.1 (seed 6107), "
            "all of seed 6108, the 2000/8000 Pa ladder, and the G4 window "
            "sensitivity (m30408 R2 did not record the window table). The "
            "physical argument (target 0.50 above the 0.36-0.40 literature "
            "band the device is calibrated to) makes a PASS highly unlikely, "
            "but the full run is required to confirm the saturation rule "
            "(delta_mu <= 0.02 across the top half 0.7/0.9/1.1) and the "
            "both-seed robustness. Next step: fetch cj8121 (or a resubmission) "
            "and replace this preliminary verdict with the full-run verdict."),
    }
    dst = os.path.join(HERE, "verdict.json")
    with open(dst, "w") as fh:
        json.dump(verdict, fh, indent=2)
    print("verdict.json (fallback) ->", dst, "verdict=FAIL")
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", type=str, default=None)
    ap.add_argument("--fallback", action="store_true")
    a = ap.parse_args()
    if a.full:
        full(a.full)
    elif a.fallback:
        fallback()
    else:
        ap.error("need --full DIR or --fallback")


if __name__ == "__main__":
    main()
