#!/usr/bin/env python
"""Entry point for DEM-DIRECT-SHEAR-CALIB benchmark.

Runs the full 3x3 ladder (mu_p in [0.3, 0.5, 0.7] x sigma_n in [2000, 4000, 8000 Pa])
and writes verdict.json with the headline comparison against the GDR MiDi anchor.

Usage:
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py --mu 0.5 --sigma 4000  # single point
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py --quick  # smoke test
"""
import sys
import os
import json
import time

# Ensure the repo root is on the path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from tensordem.shear_cell import (
    ShearCellCase,
    prepare_bed,
    simulate_shear_cell,
)

# ---------------------------------------------------------------------------
# Constants from case.json
# ---------------------------------------------------------------------------
BENCHMARK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))
ARTIFACTS_DIR = os.path.join(BENCHMARK_DIR, "artifacts")
VERDICT_PATH = os.path.join(BENCHMARK_DIR, "verdict.json")

REF_MU = 0.38
REF_BAND = (0.36, 0.40)
TOLERANCE = 0.10
STATIONARITY_TOL = 0.15
DEGENERATE_BAND = (0.98, 1.02)

MU_LADDER = [0.3, 0.5, 0.7]
SIGMA_LADDER = [2000.0, 4000.0, 8000.0]

GEOM = {
    "box_width": 0.080,
    "box_depth": 0.064,
    "fill_height": 0.080,
}


def classify(mu, mu_p, drift_rel, stationarity_tol=STATIONARITY_TOL):
    """Machine rule: is ``mu`` a bulk-friction measurement?

    Returns ``(usable, degenerate, reasons)``.
    """
    reasons = []
    degenerate = False
    if mu is None or mu != mu:  # nan
        return False, False, ["mu undefined (NaN)"]
    if drift_rel == drift_rel and abs(drift_rel) > stationarity_tol:
        reasons.append("traction not steady: |drift_rel| = %.3f > %.3f"
                       % (abs(drift_rel), stationarity_tol))
    ratio = mu / mu_p if mu_p else float("nan")
    if DEGENERATE_BAND[0] <= ratio <= DEGENERATE_BAND[1]:
        degenerate = True
        reasons.append("degenerate interface sliding: mu/mu_p = %.3f in [%.2f, %.2f]"
                       % (ratio, *DEGENERATE_BAND))
    if mu <= 0.0:
        reasons.append("non-positive mu")
    return (not reasons), degenerate, reasons


def run_point(tag, mu=0.5, sigma=4000.0, seed=6107, mu_rolling=0.05,
              consol=0.04, stationarity_tol=STATIONARITY_TOL, **geom):
    """One (mu_p, sigma_n) point: prepare bed -> shear -> compact record."""
    case = ShearCellCase(
        mu=mu, mu_rolling=mu_rolling, seed=seed, consol_time=consol,
        shear_strain_target=0.40, normal_stress=float(sigma),
        stationarity_tol=stationarity_tol, diagnostics=False,
        **geom
    )
    t0 = time.time()
    bed = prepare_bed(case)
    t_bed = time.time() - t0
    t1 = time.time()
    out = simulate_shear_cell(case, bed=bed)
    t_shear = time.time() - t1

    usable, degenerate, reasons = classify(
        out["mu_macro"], mu, out["shear_stress_drift_rel"], stationarity_tol
    )

    rec = {
        "tag": tag,
        "case": {
            "mu_p": mu, "mu_rolling": mu_rolling, "seed": seed,
            "sigma_target_pa": float(sigma),
            "kn": case.kn, "kt_ratio": case.kt_ratio,
            "restitution": case.restitution,
            "shear_velocity": case.shear_velocity,
            "consol_time_s": consol,
            "stationarity_tol": stationarity_tol,
            "timestep_s": out["timestep"],
            **geom,
        },
        "bed": {
            "n_particles": bed["n_particles"],
            "steps": bed["steps"],
            "packing_fraction": bed["packing_fraction"],
            "bed_top_m": bed["bed_top"],
            "secs": t_bed,
        },
        "level": {
            "sigma_target_pa": float(sigma),
            "sigma_pa": out["normal_stress_measured"],
            "sigma_rel_err": out["normal_stress_rel_err"],
            "tau_pa": out["shear_stress"],
            "tau_sem_pa": out["shear_stress_sem"],
            "mu_macro": out["mu_macro"],
            "mu_over_mu_p": (out["mu_macro"] / mu) if mu else float("nan"),
            "drift_rel": out["shear_stress_drift_rel"],
            "n_particles": out["n_particles"],
            "total_steps": out["total_steps"],
            "device_valid": out["valid"],
            "device_invalid_reason": out["invalid_reason"],
            "usable": usable,
            "degenerate": degenerate,
            "reject_reasons": reasons,
        },
        "secs": {"bed": t_bed, "shear": t_shear, "total": time.time() - t0},
    }
    return rec, bed


def run_ladder(mu_ladder=MU_LADDER, sigma_ladder=SIGMA_LADDER, seed=6107,
               mu_rolling=0.05, consol=0.04, stationarity_tol=STATIONARITY_TOL,
               write=True):
    """Run the full 3x3 ladder and return all results."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # Prepare ONE bed (shared across all levels)
    base_case = ShearCellCase(
        mu=0.5, mu_rolling=mu_rolling, seed=seed, consol_time=consol,
        shear_strain_target=0.40, normal_stress=4000.0,
        stationarity_tol=stationarity_tol, diagnostics=False,
        **GEOM
    )
    bed = prepare_bed(base_case)

    results = []
    for mu in mu_ladder:
        for sigma in sigma_ladder:
            tag = "mu%.1f_sigma%g" % (mu, sigma)
            case = ShearCellCase(
                mu=mu, mu_rolling=mu_rolling, seed=seed, consol_time=consol,
                shear_strain_target=0.40, normal_stress=float(sigma),
                stationarity_tol=stationarity_tol, diagnostics=False,
                **GEOM
            )
            t0 = time.time()
            out = simulate_shear_cell(case, bed=bed)
            t_shear = time.time() - t0

            usable, degenerate, reasons = classify(
                out["mu_macro"], mu, out["shear_stress_drift_rel"], stationarity_tol
            )

            rec = {
                "tag": tag,
                "case": {
                    "mu_p": mu, "mu_rolling": mu_rolling, "seed": seed,
                    "sigma_target_pa": float(sigma),
                    "kn": case.kn, "kt_ratio": case.kt_ratio,
                    "restitution": case.restitution,
                    "shear_velocity": case.shear_velocity,
                    "consol_time_s": consol,
                    "stationarity_tol": stationarity_tol,
                    "timestep_s": out["timestep"],
                    **GEOM,
                },
                "bed": {
                    "n_particles": bed["n_particles"],
                    "steps": bed["steps"],
                    "packing_fraction": bed["packing_fraction"],
                    "bed_top_m": bed["bed_top"],
                },
                "level": {
                    "sigma_target_pa": float(sigma),
                    "sigma_pa": out["normal_stress_measured"],
                    "sigma_rel_err": out["normal_stress_rel_err"],
                    "tau_pa": out["shear_stress"],
                    "tau_sem_pa": out["shear_stress_sem"],
                    "mu_macro": out["mu_macro"],
                    "mu_over_mu_p": (out["mu_macro"] / mu) if mu else float("nan"),
                    "drift_rel": out["shear_stress_drift_rel"],
                    "n_particles": out["n_particles"],
                    "total_steps": out["total_steps"],
                    "device_valid": out["valid"],
                    "device_invalid_reason": out["invalid_reason"],
                    "usable": usable,
                    "degenerate": degenerate,
                    "reject_reasons": reasons,
                },
                "secs": {"shear": t_shear, "total": time.time() - t0},
                "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py --mu %g --sigma %g" % (mu, sigma),
            }
            results.append(rec)

            if write:
                with open(os.path.join(ARTIFACTS_DIR, tag + ".json"), "w") as fh:
                    json.dump(rec, fh, indent=2)

    return results, bed


def benchmark_point(rec, ref_mu=REF_MU, tol=TOLERANCE):
    """ref vs got for one point."""
    got = rec["level"]["mu_macro"]
    err = (got / ref_mu - 1.0) if got == got else float("nan")
    return {
        "quantity": "mu_macro (quasi-static bulk friction coefficient)",
        "case": {
            "mu_p": rec["case"]["mu_p"],
            "sigma_n_pa": rec["case"]["sigma_target_pa"],
            "n_particles": rec["bed"]["n_particles"],
        },
        "ref": ref_mu,
        "ref_band": list(REF_BAND),
        "ref_source": "GDR MiDi, Eur. Phys. J. E 14, 341 (2004); Jop, Forterre & Pouliquen, Nature 441, 727 (2006)",
        "got": got,
        "abs_rel_error": abs(err) if err == err else float("nan"),
        "signed_rel_error": err,
        "tolerance": tol,
        "within_tolerance": bool(err == err and abs(err) < tol),
        "usable": rec["level"]["usable"],
        "degenerate": rec["level"]["degenerate"],
        "pass": bool(rec["level"]["usable"] and err == err and abs(err) < tol),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="DEM-DIRECT-SHEAR-CALIB benchmark")
    parser.add_argument("--quick", action="store_true", help="Quick smoke test (single point)")
    parser.add_argument("--mu", type=float, default=None, help="Single mu_p value")
    parser.add_argument("--sigma", type=float, default=None, help="Single sigma_n value")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    if args.out_dir:
        global ARTIFACTS_DIR, BENCHMARK_DIR, VERDICT_PATH
        BENCHMARK_DIR = args.out_dir
        ARTIFACTS_DIR = os.path.join(BENCHMARK_DIR, "artifacts")
        VERDICT_PATH = os.path.join(BENCHMARK_DIR, "verdict.json")

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if args.quick or (args.mu is not None and args.sigma is not None):
        # Single point mode
        mu = args.mu if args.mu is not None else 0.5
        sigma = args.sigma if args.sigma is not None else 4000.0
        rec, bed = run_point("single", mu=mu, sigma=sigma)
        bench = benchmark_point(rec)
        verdict = {
            "mission_id": "m28917",
            "round": 1,
            "verdict": "PASS" if bench["pass"] else "FAIL",
            "ref": {"mu_macro": REF_MU, "band": list(REF_BAND),
                    "source": "GDR MiDi 2004; Jop et al. 2006"},
            "got": {"mu_macro": rec["level"]["mu_macro"],
                    "sigma_pa": rec["level"]["sigma_pa"],
                    "tau_pa": rec["level"]["tau_pa"],
                    "usable": rec["level"]["usable"],
                    "degenerate": rec["level"]["degenerate"]},
            "rel_error": bench["abs_rel_error"],
            "tolerance": {"rel_tol": TOLERANCE, "quantity": "mu_macro"},
            "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py --mu %g --sigma %g" % (mu, sigma),
            "artifacts": [os.path.join(ARTIFACTS_DIR, "single.json")],
            "notes": "Single-point smoke test: mu_p=%g, sigma_n=%g Pa" % (mu, sigma),
        }
        with open(VERDICT_PATH, "w") as fh:
            json.dump(verdict, fh, indent=2)
        print("SINGLE POINT: mu_p=%g, sigma_n=%g Pa => mu_macro=%.4f, rel_err=%.2f%%, verdict=%s"
              % (mu, sigma, rec["level"]["mu_macro"], bench["abs_rel_error"] * 100, verdict["verdict"]))
        return 0 if verdict["verdict"] == "PASS" else 1

    # Full 3x3 ladder
    print("Running DEM-DIRECT-SHEAR-CALIB 3x3 ladder...")
    t0 = time.time()
    results, bed = run_ladder(write=True)
    t_total = time.time() - t0

    print("\n=== RESULTS ===")
    print("%-12s %-10s %-10s %-10s %-8s %-10s %-8s" % ("mu_p", "sigma", "sigma_meas", "tau", "mu", "drift", "usable"))
    for rec in results:
        lv = rec["level"]
        print("%-12s %-10s %-10s %-10s %-8.4f %-10.4f %-8s" % (
            rec["case"]["mu_p"],
            rec["case"]["sigma_target_pa"],
            lv["sigma_pa"],
            lv["tau_pa"],
            lv["mu_macro"],
            lv["drift_rel"],
            "OK" if lv["usable"] else "NO"))

    # Headline: sigma_n=4000 Pa, mu_p=0.5
    headline_rec = [r for r in results
                    if r["case"]["mu_p"] == 0.5 and r["case"]["sigma_target_pa"] == 4000.0]
    if not headline_rec:
        print("ERROR: no headline point found")
        return 1

    headline = headline_rec[0]
    bench = benchmark_point(headline)

    # Build per-level benchmark rows
    bench_rows = []
    for rec in results:
        bench_rows.append(benchmark_point(rec))

    verdict = {
        "mission_id": "m28917",
        "round": 1,
        "verdict": "PASS" if bench["pass"] else "FAIL",
        "ref": {
            "mu_macro": REF_MU,
            "band": list(REF_BAND),
            "source": "GDR MiDi, Eur. Phys. J. E 14, 341 (2004); Jop, Forterre & Pouliquen, Nature 441, 727 (2006): quasi-static effective friction of dense packed spheres 0.36-0.40",
        },
        "got": {
            "mu_macro": headline["level"]["mu_macro"],
            "sigma_pa": headline["level"]["sigma_pa"],
            "tau_pa": headline["level"]["tau_pa"],
            "usable": headline["level"]["usable"],
            "degenerate": headline["level"]["degenerate"],
            "drift_rel": headline["level"]["drift_rel"],
        },
        "rel_error": bench["abs_rel_error"],
        "tolerance": {"rel_tol": TOLERANCE, "quantity": "mu_macro"},
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB/run.py",
        "artifacts": [os.path.join(ARTIFACTS_DIR, r["tag"] + ".json") for r in results],
        "bench_rows": bench_rows,
        "bed": {
            "n_particles": bed["n_particles"],
            "packing_fraction": bed["packing_fraction"],
            "bed_top_m": bed["bed_top"],
            "steps": bed["steps"],
        },
        "total_secs": t_total,
        "notes": "3x3 ladder: mu_p in %s x sigma_n in %s Pa; headline at mu_p=0.5, sigma_n=4000 Pa" % (
            str(MU_LADDER), str(SIGMA_LADDER)),
    }

    with open(VERDICT_PATH, "w") as fh:
        json.dump(verdict, fh, indent=2)

    print("\n=== HEADLINE VERDICT ===")
    print("ref mu = %.2f (band %.2f-%.2f)" % (REF_MU, REF_BAND[0], REF_BAND[1]))
    print("got mu = %.4f" % headline["level"]["mu_macro"])
    print("rel_error = %.2f%%" % (bench["abs_rel_error"] * 100))
    print("tolerance = %.0f%%" % (TOLERANCE * 100))
    print("usable = %s, degenerate = %s" % (headline["level"]["usable"], headline["level"]["degenerate"]))
    print("VERDICT = %s" % verdict["verdict"])

    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
