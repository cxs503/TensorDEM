#!/usr/bin/env python
"""Entry point for the DEM-DIRECT-SHEAR-CALIB-INVERSE benchmark (m30559, R2).

Inverse calibration on the ``tensordem.shear_cell`` direct-shear device:
find the contact friction ``mu_p`` whose macroscopic friction coefficient
reproduces the registered target ``mu_macro = 0.50`` (GAP-DEM-FRICTION
criterion, tensor_benchmark_cases#2) at the headline stress 4000 Pa, over a
normal-stress ladder, with a pre-declared averaging window (last 50 % of the
strain history) and a pre-declared saturation rule.

Ladder: mu_p in {0.3, 0.5, 0.7, 0.9, 1.1} x sigma_n in {2000, 4000, 8000} Pa
x seeds {6107, 6108} = 30 points.  The bed of each seed is prepared once at
the mid-ladder mu_p = 0.5 and shared across the ladder (packing = controlled
variable), the identical device definition of
``benchmarks/DEM-DIRECT-SHEAR-MU-CALIB`` (m30408 R2, PASS).

Machine gates (from the case spec):
  G1 validity:     servo platen stays in contact (device_valid)
  G2 stationarity: |shear_stress_drift_rel| <= 0.15
  G3 degeneracy:   mu_macro/mu_p NOT in [0.98, 1.02] (interface slip)
  G4 window:       |mu(W) - mu(50)|/mu(50) <= 0.10 for W in {20,30,50,70,90,100}

PASS = exists mu_p on the ladder with |mu_macro - 0.50|/0.50 <= 0.10 at
4000 Pa, G1..G4 satisfied, for BOTH seeds (pre-declared interpretation,
see case.json protocol.predeclared_interpretations.pass_rule_seeds).

Usage:
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/run.py \
        --out artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/run.py --quick
"""
import argparse
import inspect
import json
import math
import os
import sys
import time

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402

from tensordem.shear_cell import (  # noqa: E402
    ShearCellCase,
    prepare_bed,
    simulate_shear_cell,
)

CASE_PATH = os.path.join(BENCHMARK_DIR, "case.json")

MISSION_ID = "m30613"
ROUND = 3
TARGET_MU = 0.50
WINDOWS = (20, 30, 50, 70, 90, 100)
HEADLINE_SIGMA = 4000.0


def load_case(path=None):
    with open(path or CASE_PATH) as fh:
        return json.load(fh)


def make_case(p, mu, sigma, seed, case=None, **over):
    """Build a ShearCellCase from the spec params (single source of truth).

    Protocol knots not in the machine-ingested spec are read from the
    case.json ``protocol.protocol_knots_not_in_spec`` block so the executed
    protocol always matches the documented one (identical device definition
    to benchmarks/DEM-DIRECT-SHEAR-MU-CALIB, m30408 R2).
    """
    allowed = set(inspect.signature(ShearCellCase).parameters)
    knots = {}
    if case is not None:
        knots = {k: v for k, v in
                 case.get("protocol", {}).get("protocol_knots_not_in_spec", {}).items()
                 if k in allowed}
    kw = dict(
        radius=p["particle_radius_m"],
        density=p["particle_density_kg_m3"],
        mu=mu,
        restitution=p["restitution"],
        shear_velocity=p["shear_velocity_m_s"],
        shear_strain_target=p["shear_strain_target"],
        normal_stress=float(sigma),
        stationarity_tol=p["stationarity_tol"],
        seed=int(seed),
        sample_every=p["sample_every"],
        diagnostics=False,
    )
    kw.update(knots)
    kw.update(over)
    return ShearCellCase(**kw)


def window_mu(tau_hist, sig_hist, pct):
    """mu(W) = mean(tau over last W%) / mean(sigma_n over last W%)."""
    n = len(tau_hist)
    if n == 0:
        return float("nan")
    k = max(1, int(round(n * pct / 100.0)))
    tau = np.asarray(tau_hist[-k:], dtype=np.float64)
    sig = np.asarray(sig_hist[-k:], dtype=np.float64)
    m = float(sig.mean())
    if m <= 0.0:
        return float("nan")
    return float(tau.mean() / m)


def classify(mu, mu_p, drift_rel, window_table, p):
    """Machine gates G2 (stationarity), G3 (degeneracy), G4 (window).

    Returns ``(g2_ok, g3_ok, g4_ok, degenerate, reasons)``.
    """
    reasons = []
    degenerate = False
    if mu is None or mu != mu:  # NaN
        return False, False, False, False, ["mu undefined (NaN)"]
    tol = p["stationarity_tol"]
    g2_ok = not (drift_rel == drift_rel and abs(drift_rel) > tol)
    if not g2_ok:
        reasons.append("G2 stationarity: |drift_rel| = %.4f > %.3f"
                       % (abs(drift_rel), tol))
    lo, hi = p["degenerate_band"]
    ratio = mu / mu_p if mu_p else float("nan")
    g3_ok = True
    if ratio == ratio and lo <= ratio <= hi:
        degenerate = True
        g3_ok = False
        reasons.append("G3 degeneracy: mu/mu_p = %.3f in [%.2f, %.2f] "
                       "(interface slip, bulk friction not mobilized)"
                       % (ratio, lo, hi))
    if mu <= 0.0:
        reasons.append("non-positive mu")
    base = window_table.get("50", float("nan"))
    g4_ok = False
    if base != base or base <= 0.0:
        reasons.append("G4 window: mu(50) undefined")
    else:
        worst = 0.0
        for w in WINDOWS:
            mw = window_table.get(str(w), float("nan"))
            if mw != mw:
                reasons.append("G4 window: mu(%d) undefined" % w)
                break
            worst = max(worst, abs(mw - base) / base)
        g4_ok = worst <= 0.10
        if not g4_ok:
            reasons.append("G4 window sensitivity: max |mu(W)-mu(50)|/mu(50) "
                           "= %.4f > 0.10" % worst)
    return g2_ok, g3_ok, g4_ok, degenerate, reasons


def run_point(tag, p, mu, sigma, seed, bed=None, case=None):
    """One (seed, mu_p, sigma_n) point: (optional shared bed) -> shear -> record."""
    case = make_case(p, mu, sigma, seed, case=case)
    t0 = time.time()
    if bed is None:
        bed = prepare_bed(case)
    t_bed = time.time() - t0
    t1 = time.time()
    out = simulate_shear_cell(case, bed=bed)
    t_shear = time.time() - t1

    tau_hist = out["shear_stress_history"]
    sig_hist = out["normal_stress_history"]
    window_table = {str(w): window_mu(tau_hist, sig_hist, w) for w in WINDOWS}

    g2_ok, g3_ok, g4_ok, degenerate, reasons = classify(
        out["mu_macro"], mu, out["shear_stress_drift_rel"], window_table, p)
    g1_ok = bool(out["valid"])
    if not g1_ok:
        reasons.append("G1 validity: platen lost contact (%s)"
                       % out["invalid_reason"])

    rec = {
        "tag": tag,
        "case": {
            "seed": int(seed),
            "mu_p": mu,
            "mu_rolling": case.mu_rolling,
            "sigma_target_pa": float(sigma),
            "kn": case.kn,
            "kt_ratio": case.kt_ratio,
            "restitution": case.restitution,
            "shear_velocity": case.shear_velocity,
            "timestep_s": out["timestep"],
            "shear_strain_target": case.shear_strain_target,
            "shear_strain_reached": out["shear_strain_reached"],
            "shear_stop_reason": out["shear_stop_reason"],
            "tangential_damping_ratio": case.tangential_damping_ratio,
            "tangential_damping_match_normal": case.tangential_damping_match_normal,
            "wall_spin_friction": case.wall_spin_friction,
            "sample_mode": case.sample_mode,
            "box_width": case.box_width,
            "box_depth": case.box_depth,
            "fill_height": case.fill_height,
            "radius": case.radius,
            "density": case.density,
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
            "tau_floor_pa": out["floor_shear_stress"],
            "tau_platen_vs_floor_rel": out["tau_platen_vs_floor_rel"],
            "n_particles": out["n_particles"],
            "total_steps": out["total_steps"],
            "window_table": window_table,
            "g1_platen_contact": g1_ok,
            "g2_stationarity": g2_ok,
            "g3_degeneracy": g3_ok,
            "g4_window": g4_ok,
            "device_valid": out["valid"],
            "device_invalid_reason": out["invalid_reason"],
            "usable": bool(g1_ok and g2_ok and g3_ok and g4_ok),
            "reject_reasons": reasons,
        },
        "secs": {"bed": t_bed, "shear": t_shear, "total": time.time() - t0},
    }
    return rec, bed


_WORKER: dict = {}


def _init_worker(beds, p, case):
    """Fork-time initialiser: the shared beds (one per seed) and the spec."""
    _WORKER["beds"] = beds
    _WORKER["p"] = p
    _WORKER["case"] = case


def _run_one(job):
    """One ladder point in a worker process (deterministic, independent)."""
    seed, mu, sigma = job
    tag = "s%d_mu%.1f_sigma%g" % (seed, mu, sigma)
    rec, _ = run_point(tag, _WORKER["p"], mu, sigma, seed,
                       bed=_WORKER["beds"][seed], case=_WORKER["case"])
    return rec


def run_ladder(p, case, jobs):
    """Full 5x3x2 ladder; ONE shared bed per seed (design protocol).

    ``jobs > 1`` runs the points in parallel worker processes (fork); each
    bed is prepared once in the parent and inherited, so every level of a
    seed starts from the *same* packing (controlled variable) and each point
    stays bit-deterministic.
    """
    beds = {}
    for seed in p["seeds"]:
        base = make_case(p, 0.5, HEADLINE_SIGMA, seed, case=case)
        beds[int(seed)] = prepare_bed(base)
    grid = [(int(seed), mu, float(sigma)) for seed in p["seeds"]
            for mu in p["mu_p_ladder"]
            for sigma in p["sigma_n_levels_Pa"]]
    if jobs and jobs > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(jobs, len(grid)),
                      initializer=_init_worker,
                      initargs=(beds, p, case)) as pool:
            results = pool.map(_run_one, grid)
    else:
        _init_worker(beds, p, case)
        results = [_run_one(job) for job in grid]
    order = {(s, m, sg): i for i, (s, m, sg) in enumerate(grid)}
    results.sort(key=lambda r: order[(r["case"]["seed"],
                                      r["case"]["mu_p"],
                                      r["case"]["sigma_target_pa"])])
    return results, beds


def _headline_row(results, seed, mu_p):
    for r in results:
        if (r["case"]["seed"] == seed and r["case"]["mu_p"] == mu_p
                and r["case"]["sigma_target_pa"] == HEADLINE_SIGMA):
            return r
    return None


def analyze(results, p, case):
    """Inverse-calibration decision: gates, target test, saturation rule."""
    tol = float(case["tolerance"]["rel_tol"])
    seeds = [int(s) for s in p["seeds"]]
    ladder = list(p["mu_p_ladder"])
    top_half = ladder[len(ladder) // 2:]  # 5-point ladder -> [0.7, 0.9, 1.1]

    per_seed = {}
    for seed in seeds:
        rows = []
        for mu_p in ladder:
            r = _headline_row(results, seed, mu_p)
            lv = r["level"]
            mu = lv["mu_macro"]
            err = abs(mu - TARGET_MU) / TARGET_MU if mu == mu else float("nan")
            sgn = (mu - TARGET_MU) / TARGET_MU if mu == mu else float("nan")
            rows.append({
                "mu_p": mu_p,
                "mu_macro": mu,
                "abs_rel_error_vs_target": err,
                "signed_rel_error_vs_target": sgn,
                "g1_platen_contact": lv["g1_platen_contact"],
                "g2_stationarity": lv["g2_stationarity"],
                "g3_degeneracy": lv["g3_degeneracy"],
                "g4_window": lv["g4_window"],
                "usable": lv["usable"],
                "within_tolerance": bool(err == err and err <= tol),
                "passes": bool(lv["usable"] and err == err and err <= tol),
                "window_table": lv["window_table"],
                "drift_rel": lv["drift_rel"],
                "shear_strain_reached": r["case"]["shear_strain_reached"],
                "shear_stop_reason": r["case"]["shear_stop_reason"],
            })
        top_mus = [row["mu_macro"] for row in rows
                   if row["mu_p"] in top_half and row["mu_macro"] == row["mu_macro"]]
        delta = (max(top_mus) - min(top_mus)) if top_mus else float("nan")
        sat = bool(delta == delta and delta <= 0.02
                   and max(top_mus) < TARGET_MU * (1.0 - tol))
        per_seed[seed] = {
            "rows": rows,
            "saturation": {
                "top_half_mu_p": top_half,
                "delta_mu": delta,
                "max_mu": max(top_mus) if top_mus else float("nan"),
                "saturated_below_target": sat,
            },
        }

    def passes_at(seed, mu_p):
        for row in per_seed[seed]["rows"]:
            if row["mu_p"] == mu_p:
                return row["passes"]
        return False

    passing_both = [m for m in ladder
                    if all(passes_at(s, m) for s in seeds)]
    verdict = "PASS" if passing_both else "FAIL"

    # closest approach to the target (reported regardless of the verdict)
    best = None
    for m in ladder:
        errs = []
        for s in seeds:
            for row in per_seed[s]["rows"]:
                if row["mu_p"] == m and row["abs_rel_error_vs_target"] == row["abs_rel_error_vs_target"]:
                    errs.append(row["abs_rel_error_vs_target"])
        if not errs:
            continue
        worst = max(errs)
        if best is None or worst < best["worst_abs_rel_error"]:
            best = {
                "mu_p": m,
                "worst_abs_rel_error": worst,
                "mu_macro_per_seed": {
                    str(s): next(r["mu_macro"] for r in per_seed[s]["rows"]
                                 if r["mu_p"] == m)
                    for s in seeds
                },
            }

    fail_stage = None
    fail_reason = None
    if verdict == "FAIL":
        both_sat = all(per_seed[s]["saturation"]["saturated_below_target"]
                       for s in seeds)
        if both_sat:
            fail_stage = "macro_mu_saturation_below_target"
            sat_vals = [per_seed[s]["saturation"]["max_mu"] for s in seeds]
            fail_reason = (
                "the macroscopic response saturates below the target: on the "
                "top half of the ladder (mu_p = %s) at 4000 Pa, delta_mu <= 0.02 "
                "and max mu_macro = %s < %.2f for both seeds; no contact "
                "friction on the ladder can mobilise the registered target "
                "mu_macro = %.2f" % (", ".join("%.1f" % m for m in top_half),
                                     ", ".join("%.4f" % v for v in sat_vals),
                                     TARGET_MU * (1.0 - tol), TARGET_MU))
        else:
            fail_stage = "no_ladder_point_within_tolerance"
            fail_reason = (
                "no mu_p on the ladder gives |mu_macro - %.2f|/%.2f <= %.2f "
                "with G1..G4 satisfied for both seeds at 4000 Pa"
                % (TARGET_MU, TARGET_MU, tol))

    # stress-ladder table (all 30 points, for reporting)
    ladder_table = []
    for r in results:
        lv = r["level"]
        ladder_table.append({
            "seed": r["case"]["seed"],
            "mu_p": r["case"]["mu_p"],
            "sigma_target_pa": r["case"]["sigma_target_pa"],
            "sigma_pa": lv["sigma_pa"],
            "tau_pa": lv["tau_pa"],
            "mu_macro": lv["mu_macro"],
            "drift_rel": lv["drift_rel"],
            "usable": lv["usable"],
            "shear_strain_reached": r["case"]["shear_strain_reached"],
        })

    return {
        "verdict": verdict,
        "fail_stage": fail_stage,
        "fail_reason": fail_reason,
        "target_mu_macro": TARGET_MU,
        "tolerance": tol,
        "headline_sigma_pa": HEADLINE_SIGMA,
        "calibrated_mu_p_star": passing_both[0] if passing_both else None,
        "passing_mu_p_both_seeds": passing_both,
        "closest_approach": best,
        "per_seed_headline": per_seed,
        "stress_ladder_table": ladder_table,
        "windows": list(WINDOWS),
    }


def build_verdict(analysis, results, beds, p, case, t_total, out_dir):
    ref_entry = case["ref"][0]
    tol = float(case["tolerance"]["rel_tol"])
    seeds = [int(s) for s in p["seeds"]]
    best = analysis["closest_approach"]

    got = {}
    rel_error = {}
    if analysis["verdict"] == "PASS" and best is not None:
        for s in seeds:
            got["mu_macro_seed%d" % s] = best["mu_macro_per_seed"][str(s)]
        rel_error = {
            "target_mu_macro_worst_over_seeds": best["worst_abs_rel_error"],
        }
    else:
        if best is not None:
            for s in seeds:
                got["closest_mu_macro_seed%d" % s] = best["mu_macro_per_seed"][str(s)]
            rel_error = {
                "closest_approach_worst_over_seeds": best["worst_abs_rel_error"],
            }
        got["closest_approach_mu_p"] = best["mu_p"] if best else None
        for s in seeds:
            sat = analysis["per_seed_headline"][s]["saturation"]
            got["saturation_max_mu_seed%d" % s] = sat["max_mu"]
            got["saturation_delta_mu_seed%d" % s] = sat["delta_mu"]

    n_usable = sum(1 for r in results if r["level"]["usable"])
    notes = (
        "Inverse calibration on the tensordem.shear_cell device (identical "
        "definition to benchmarks/DEM-DIRECT-SHEAR-MU-CALIB, m30408 R2): "
        "5 mu_p x 3 sigma_n x 2 seeds = 30 points, one shared bed per seed "
        "(prepared at mu_p = 0.5, packing = controlled variable). Headline: "
        "sigma_n = 4000 Pa, target mu_macro = %.2f (registered "
        "GAP-DEM-FRICTION criterion), tol = %.0f%%, pre-declared window = "
        "last 50%% of the strain history. PASS rule (pre-declared): exists "
        "mu_p with |mu_macro - target|/target <= tol and G1..G4 for BOTH "
        "seeds. usable %d/30 points; total wall %.1f s. "
        % (TARGET_MU, tol * 100.0, n_usable, t_total))
    if analysis["verdict"] == "PASS":
        notes += ("calibrated mu_p* = %.1f reproduces the target for both "
                  "seeds" % analysis["calibrated_mu_p_star"])
    else:
        notes += "fail_stage = %s; %s" % (analysis["fail_stage"],
                                          analysis["fail_reason"])
    notes += (" The literature anchor 0.38 (GDR MiDi 2004 / Jop 2006) is a "
              "secondary cross-check only, NOT the registered criterion "
              "(M15159 board audit).")

    return {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": analysis["verdict"],
        "fail_stage": analysis["fail_stage"],
        "fail_reason": analysis["fail_reason"],
        "ref": {
            "target_mu_macro": float(ref_entry["value"]),
            "source": ref_entry["source"],
            "locator": ref_entry["locator"],
            "secondary_cross_check": {
                "mu_macro_substituted_anchor":
                    float(case["ref"][2]["value"]),
                "mu_macro_window_spread_m15159":
                    float(case["ref"][1]["value"]),
            },
        },
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "calibrated_mu_p_star": analysis["calibrated_mu_p_star"],
        "passing_mu_p_both_seeds": analysis["passing_mu_p_both_seeds"],
        "closest_approach": best,
        "per_seed_headline": analysis["per_seed_headline"],
        "stress_ladder_table": analysis["stress_ladder_table"],
        "windows": analysis["windows"],
        "beds": {
            str(s): {
                "n_particles": beds[s]["n_particles"],
                "steps": beds[s]["steps"],
                "packing_fraction": beds[s]["packing_fraction"],
                "bed_top_m": beds[s]["bed_top"],
            } for s in seeds
        },
        "n_points": len(results),
        "n_usable": n_usable,
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/run.py "
                      "--out artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE"),
        "artifacts": [
            "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json",
            "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/run.py",
            "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json",
            "artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/results.json",
            "artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/verdict.json",
        ] + ["artifacts/DEM-DIRECT-SHEAR-CALIB-INVERSE/artifacts/%s.json"
             % r["tag"] for r in results],
        "notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(
        description="DEM-DIRECT-SHEAR-CALIB-INVERSE benchmark (m30559)")
    parser.add_argument("--out", type=str, default=None,
                        help="output directory (default: the benchmark dir)")
    parser.add_argument("--case", type=str, default=None,
                        help="alternative case.json")
    parser.add_argument("--jobs", type=int, default=0,
                        help="parallel worker processes (0 = auto)")
    parser.add_argument("--quick", action="store_true",
                        help="single smoke point (seed 6107, mu_p 0.5, 4000 Pa)")
    args = parser.parse_args()

    out_dir = args.out or BENCHMARK_DIR
    art_dir = os.path.join(out_dir, "artifacts")
    os.makedirs(art_dir, exist_ok=True)

    case = load_case(args.case)
    p = case["params"]
    seeds = [int(s) for s in p["seeds"]]

    if args.quick:
        seed, mu, sigma = seeds[0], 0.5, HEADLINE_SIGMA
        rec, bed = run_point("quick", p, mu, sigma, seed, case=case)
        lv = rec["level"]
        err = abs(lv["mu_macro"] - TARGET_MU) / TARGET_MU
        print("QUICK: seed=%d mu_p=%.1f sigma=%g Pa -> mu_macro=%.4f "
              "(err vs target %.1f%%), usable=%s, windows=%s"
              % (seed, mu, sigma, lv["mu_macro"], err * 100.0, lv["usable"],
                 {k: round(v, 4) for k, v in lv["window_table"].items()}))
        with open(os.path.join(art_dir, "quick.json"), "w") as fh:
            json.dump(rec, fh, indent=2)
        return 0

    n_jobs = args.jobs if args.jobs > 0 else min(
        len(p["mu_p_ladder"]) * len(p["sigma_n_levels_Pa"]) * len(seeds),
        os.cpu_count() or 1)
    print("Running DEM-DIRECT-SHEAR-CALIB-INVERSE ladder: %d mu_p x %d "
          "sigma_n x %d seeds = %d points (%d workers)..."
          % (len(p["mu_p_ladder"]), len(p["sigma_n_levels_Pa"]), len(seeds),
             len(p["mu_p_ladder"]) * len(p["sigma_n_levels_Pa"]) * len(seeds),
             n_jobs))
    t0 = time.time()
    results, beds = run_ladder(p, case, jobs=n_jobs)
    t_total = time.time() - t0

    for rec in results:
        with open(os.path.join(art_dir, rec["tag"] + ".json"), "w") as fh:
            json.dump(rec, fh, indent=2)

    analysis = analyze(results, p, case)
    verdict = build_verdict(analysis, results, beds, p, case, t_total, out_dir)
    with open(os.path.join(out_dir, "verdict.json"), "w") as fh:
        json.dump(verdict, fh, indent=2)
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump({
            "params": p,
            "protocol_knots": case["protocol"]["protocol_knots_not_in_spec"],
            "predeclared_interpretations":
                case["protocol"]["predeclared_interpretations"],
            "beds": verdict["beds"],
            "points": [
                {"tag": r["tag"], "case": r["case"], "bed": r["bed"],
                 "level": r["level"], "secs": r["secs"]}
                for r in results
            ],
            "analysis": analysis,
            "wall_secs": t_total,
        }, fh, indent=2)

    print("\n=== HEADLINE (sigma_n = %g Pa) ===" % HEADLINE_SIGMA)
    for seed in seeds:
        print("seed %d:" % seed)
        for row in analysis["per_seed_headline"][seed]["rows"]:
            print("  mu_p=%.1f  mu_macro=%.4f  err_vs_target=%+.1f%%  "
                  "G1=%s G2=%s G3=%s G4=%s  %s"
                  % (row["mu_p"], row["mu_macro"],
                     row["signed_rel_error_vs_target"] * 100.0
                     if row["signed_rel_error_vs_target"] == row["signed_rel_error_vs_target"]
                     else float("nan"),
                     row["g1_platen_contact"], row["g2_stationarity"],
                     row["g3_degeneracy"], row["g4_window"],
                     "PASS" if row["passes"] else ""))
        sat = analysis["per_seed_headline"][seed]["saturation"]
        print("  saturation(top half %s): delta_mu=%.4f max=%.4f sat_below_target=%s"
              % (sat["top_half_mu_p"], sat["delta_mu"], sat["max_mu"],
                 sat["saturated_below_target"]))
    print("\nVERDICT: %s%s" % (
        verdict["verdict"],
        ("  fail_stage=%s" % verdict["fail_stage"]) if verdict["fail_stage"] else ""))
    print("total wall %.1f s; artifacts in %s" % (t_total, out_dir))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
