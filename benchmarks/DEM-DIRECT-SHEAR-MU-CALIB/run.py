#!/usr/bin/env python
"""Entry point for the DEM-DIRECT-SHEAR-MU-CALIB benchmark (m30353, round 1).

Runs the 3x3 ladder (mu_p in [0.3, 0.5, 0.7] x sigma_n in [2000, 4000, 8000] Pa)
on the ``tensordem.shear_cell`` direct-shear device and writes ``verdict.json``
with the headline comparison against the quasi-static dense-sphere literature
anchor ``mu_macro = 0.38`` (band 0.36-0.40), ``rel_tol = 10%``.

Headline point: mu_p = 0.5, sigma_n = 4000 Pa (design precedent:
``benchmarks/DEM-DIRECT-SHEAR-CALIB/verdict.json``, m28917).

Machine gates (from the case spec):
  G1 validity:    servo platen stays in contact (device_valid)
  G2 stationarity: |shear_stress_drift_rel| <= stationarity_tol
  G3 degeneracy:  mu_macro/mu_p NOT in degenerate_band (interface slip)

PASS = headline passes G1+G2+G3 AND |mu_macro - 0.38|/0.38 <= 0.10.

Usage:
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py --mu 0.5 --sigma 4000
    PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py --quick
"""
import argparse
import inspect
import json
import os
import sys
import time

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tensordem.shear_cell import (  # noqa: E402
    ShearCellCase,
    prepare_bed,
    simulate_shear_cell,
)

CASE_PATH = os.path.join(BENCHMARK_DIR, "case.json")
ARTIFACTS_DIR = os.path.join(BENCHMARK_DIR, "artifacts")
VERDICT_PATH = os.path.join(BENCHMARK_DIR, "verdict.json")

MISSION_ID = "m30408"
ROUND = 2


def load_case(path=None):
    with open(path or CASE_PATH) as fh:
        return json.load(fh)


def make_case(p, mu, sigma, case=None, **over):
    """Build a ShearCellCase from the spec params (single source of truth).

    Protocol knots not in the machine-ingested spec (mu_rolling, consol_time,
    settle_*, servo_*, wall_mu, gravity) are read from the case.json
    ``protocol.protocol_knots_not_in_spec`` block so the executed protocol
    always matches the documented one.
    """
    # only the knots that are actual ShearCellCase fields are forwarded; the
    # block also carries documentation-only keys (notes), which must not end
    # up as constructor arguments
    allowed = set(inspect.signature(ShearCellCase).parameters)
    knots = {}
    if case is not None:
        knots = {k: v for k, v in
                 case.get("protocol", {}).get("protocol_knots_not_in_spec", {}).items()
                 if k in allowed}
    kw = dict(
        radius=p["radius"],
        density=p["density"],
        mu=mu,
        restitution=p["restitution"],
        kn=p["kn"],
        kt_ratio=p["kt_over_kn"],
        dt=p["dt"],
        seed=p["seed"],
        box_width=p["box_width"],
        box_depth=p["box_depth"],
        fill_height=p["fill_height"],
        shear_velocity=p["shear_velocity"],
        shear_strain_target=p["shear_strain_target"],
        normal_stress=float(sigma),
        stationarity_tol=p["stationarity_tol"],
        diagnostics=False,
    )
    kw.update(knots)
    kw.update(over)
    return ShearCellCase(**kw)


def classify(mu, mu_p, drift_rel, p):
    """Machine gates G2 (stationarity) and G3 (degeneracy).

    Returns ``(ok, degenerate, reasons)``.
    """
    reasons = []
    degenerate = False
    if mu is None or mu != mu:  # NaN
        return False, False, ["mu undefined (NaN)"]
    tol = p["stationarity_tol"]
    if drift_rel == drift_rel and abs(drift_rel) > tol:
        reasons.append("G2 stationarity: |drift_rel| = %.4f > %.3f"
                       % (abs(drift_rel), tol))
    lo, hi = p["degenerate_band"]
    ratio = mu / mu_p if mu_p else float("nan")
    if ratio == ratio and lo <= ratio <= hi:
        degenerate = True
        reasons.append("G3 degeneracy: mu/mu_p = %.3f in [%.2f, %.2f] "
                       "(interface slip, bulk friction not mobilized)"
                       % (ratio, lo, hi))
    if mu <= 0.0:
        reasons.append("non-positive mu")
    return (not reasons), degenerate, reasons


def run_point(tag, p, mu, sigma, bed=None, case=None):
    """One (mu_p, sigma_n) point: (optional shared bed) -> shear -> record."""
    case = make_case(p, mu, sigma, case=case)
    t0 = time.time()
    if bed is None:
        bed = prepare_bed(case)
    t_bed = time.time() - t0
    t1 = time.time()
    out = simulate_shear_cell(case, bed=bed)
    t_shear = time.time() - t1

    g2_ok, degenerate, reasons = classify(
        out["mu_macro"], mu, out["shear_stress_drift_rel"], p)
    g1_ok = bool(out["valid"])
    if not g1_ok:
        reasons.append("G1 validity: platen lost contact (%s)"
                       % out["invalid_reason"])

    rec = {
        "tag": tag,
        "case": {
            "mu_p": mu,
            "mu_rolling": case.mu_rolling,
            "seed": p["seed"],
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
            "g1_platen_contact": g1_ok,
            "g2_stationarity": g2_ok,
            "g3_degeneracy": not degenerate,
            "device_valid": out["valid"],
            "device_invalid_reason": out["invalid_reason"],
            "usable": bool(g1_ok and g2_ok and not degenerate),
            "reject_reasons": reasons,
        },
        "secs": {"bed": t_bed, "shear": t_shear, "total": time.time() - t0},
    }
    return rec, bed


_WORKER: dict = {}


def _init_worker(bed, p, case):
    """Fork-time initialiser: the shared bed and the case spec."""
    _WORKER["bed"] = bed
    _WORKER["p"] = p
    _WORKER["case"] = case


def _run_one(job):
    """One ladder point in a worker process (deterministic, independent)."""
    mu, sigma = job
    tag = "mu%.1f_sigma%g" % (mu, sigma)
    rec, _ = run_point(tag, _WORKER["p"], mu, sigma,
                       bed=_WORKER["bed"], case=_WORKER["case"])
    rec["repro_cmd"] = (
        "PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/"
        "run.py --mu %g --sigma %g" % (mu, sigma))
    return rec


def run_ladder(p, write=True, case=None, jobs=1):
    """Full 3x3 ladder; ONE shared bed across all levels (design protocol).

    ``jobs > 1`` runs the nine points in parallel worker processes (fork); the
    bed is prepared once in the parent and inherited, so every level still
    starts from the *same* packing (controlled variable) and each point stays
    bit-deterministic.
    """
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    base = make_case(p, 0.5, 4000.0, case=case)
    bed = prepare_bed(base)
    grid = [(mu, float(sigma)) for mu in p["mu_p_ladder"]
            for sigma in p["sigma_n_levels_Pa"]]
    if jobs and jobs > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(jobs, len(grid)),
                      initializer=_init_worker,
                      initargs=(bed, p, case)) as pool:
            results = pool.map(_run_one, grid)
    else:
        _init_worker(bed, p, case)
        results = [_run_one(job) for job in grid]
    # keep the ladder order (mu_p major, sigma minor)
    order = {(mu, sigma): i for i, (mu, sigma) in enumerate(grid)}
    results.sort(key=lambda r: order[(r["case"]["mu_p"],
                                      r["case"]["sigma_target_pa"])])
    for rec in results:
        if write:
            with open(os.path.join(ARTIFACTS_DIR, rec["tag"] + ".json"), "w") as fh:
                json.dump(rec, fh, indent=2)
    return results, bed


def benchmark_row(rec, ref_mu, tol):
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
        "got": got,
        "abs_rel_error": abs(err) if err == err else float("nan"),
        "signed_rel_error": err,
        "tolerance": tol,
        "within_tolerance": bool(err == err and abs(err) <= tol),
        "usable": rec["level"]["usable"],
        "pass": bool(rec["level"]["usable"] and err == err and abs(err) <= tol),
    }


def write_verdict(payload):
    with open(VERDICT_PATH, "w") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="DEM-DIRECT-SHEAR-MU-CALIB benchmark (m30353)")
    parser.add_argument("--quick", action="store_true",
                        help="single headline point (smoke test)")
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--case", type=str, default=None,
                        help="alternative case.json (model/protocol variants)")
    parser.add_argument("--jobs", type=int, default=0,
                        help="parallel worker processes for the ladder "
                             "(0 = auto: min(9, cpu_count))")
    args = parser.parse_args()

    if args.out_dir:
        global ARTIFACTS_DIR, VERDICT_PATH
        ARTIFACTS_DIR = os.path.join(args.out_dir, "artifacts")
        VERDICT_PATH = os.path.join(args.out_dir, "verdict.json")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    case = load_case(args.case)
    p = case["params"]
    n_jobs = args.jobs if args.jobs > 0 else min(
        len(p["mu_p_ladder"]) * len(p["sigma_n_levels_Pa"]),
        os.cpu_count() or 1)
    ref_entry = case["ref"][0]
    ref_mu = float(ref_entry["value"])
    tol = float(case["tolerance"]["rel_tol"])
    hl = case["protocol"]["headline_point"]

    if args.quick or (args.mu is not None and args.sigma is not None):
        mu = args.mu if args.mu is not None else hl["mu_p"]
        sigma = args.sigma if args.sigma is not None else hl["sigma_n_pa"]
        rec, _ = run_point("single", p, mu, sigma, case=case)
        row = benchmark_row(rec, ref_mu, tol)
        verdict = {
            "mission_id": MISSION_ID,
            "round": ROUND,
            "verdict": "PASS" if row["pass"] else "FAIL",
            "ref": {"mu_macro": ref_mu,
                    "source": ref_entry["source"]},
            "got": {"mu_macro": rec["level"]["mu_macro"],
                    "sigma_pa": rec["level"]["sigma_pa"],
                    "tau_pa": rec["level"]["tau_pa"],
                    "usable": rec["level"]["usable"],
                    "degenerate": not rec["level"]["g3_degeneracy"]},
            "rel_error": row["abs_rel_error"],
            "tolerance": {"rel_tol": tol, "quantity": "mu_macro"},
            "repro_cmd": ("PYTHONPATH=src python "
                          "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py "
                          "--mu %g --sigma %g" % (mu, sigma)),
            "artifacts": [os.path.join(ARTIFACTS_DIR, "single.json")],
            "notes": "single-point run mu_p=%g sigma_n=%g Pa" % (mu, sigma),
        }
        with open(os.path.join(ARTIFACTS_DIR, "single.json"), "w") as fh:
            json.dump(rec, fh, indent=2)
        write_verdict(verdict)
        print("SINGLE POINT: mu_p=%g sigma_n=%g Pa => mu_macro=%.4f "
              "rel_err=%.2f%% verdict=%s"
              % (mu, sigma, rec["level"]["mu_macro"],
                 row["abs_rel_error"] * 100.0, verdict["verdict"]))
        return 0 if verdict["verdict"] == "PASS" else 1

    print("Running DEM-DIRECT-SHEAR-MU-CALIB 3x3 ladder (%s, %d workers)..."
          % (MISSION_ID, n_jobs))
    t0 = time.time()
    results, bed = run_ladder(p, write=True, case=case, jobs=n_jobs)
    t_total = time.time() - t0

    print("\n=== RESULTS ===")
    print("%-14s %-9s %-10s %-9s %-8s %-9s %-6s %-6s %-6s %s"
          % ("tag", "sigma_t", "sigma_m", "tau", "mu", "drift",
             "G1", "G2", "G3", "reject"))
    for rec in results:
        lv = rec["level"]
        print("%-14s %-9g %-10.1f %-9.1f %-8.4f %-9.4f %-6s %-6s %-6s %s"
              % (rec["tag"], rec["case"]["sigma_target_pa"],
                 lv["sigma_pa"], lv["tau_pa"], lv["mu_macro"],
                 lv["drift_rel"],
                 "OK" if lv["g1_platen_contact"] else "NO",
                 "OK" if lv["g2_stationarity"] else "NO",
                 "OK" if lv["g3_degeneracy"] else "NO",
                 "; ".join(lv["reject_reasons"]) or "-"))

    headline = [r for r in results
                if r["case"]["mu_p"] == hl["mu_p"]
                and r["case"]["sigma_target_pa"] == hl["sigma_n_pa"]]
    if not headline:
        print("ERROR: headline point not found")
        return 1
    hrow = benchmark_row(headline[0], ref_mu, tol)
    rows = [benchmark_row(r, ref_mu, tol) for r in results]

    n_usable = sum(1 for r in results if r["level"]["usable"])
    notes = ("headline mu_p=%.1f sigma_n=%g Pa: mu_macro=%.4f vs ref=%.2f "
             "(band 0.36-0.40), rel_error=%.1f%%, tol=%.0f%%; "
             "usable %d/9 points; bed n=%d (spec %d), packing=%.3f "
             "(spec %.3f); total wall %.1f s; "
             "adaptive shear protocol: declared strain %.2f is the MINIMUM, "
             "headline sheared to gamma=%.3f (%s); "
             "contact model: tangential dashpot (zeta_t = zeta_n), wall spin "
             "kinematics, block-averaged traction sampling"
             % (hl["mu_p"], hl["sigma_n_pa"], hrow["got"], ref_mu,
                hrow["abs_rel_error"] * 100.0, tol * 100.0, n_usable,
                bed["n_particles"], p["n_particles"],
                bed["packing_fraction"], p["bed_packing_fraction"],
                t_total, p["shear_strain_target"],
                headline[0]["case"].get("shear_strain_reached", float("nan")),
                headline[0]["case"].get("shear_stop_reason", "-")))
    if not hrow["usable"]:
        notes += "; headline rejected: " + "; ".join(
            headline[0]["level"]["reject_reasons"])

    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if hrow["pass"] else "FAIL",
        "ref": {
            "mu_macro": ref_mu,
            "band": [0.36, 0.40],
            "source": ref_entry["source"],
            "locator": ref_entry["locator"],
        },
        "got": {
            "mu_macro": hrow["got"],
            "sigma_pa": headline[0]["level"]["sigma_pa"],
            "tau_pa": headline[0]["level"]["tau_pa"],
            "tau_sem_pa": headline[0]["level"]["tau_sem_pa"],
            "usable": hrow["usable"],
            "degenerate": not headline[0]["level"]["g3_degeneracy"],
            "drift_rel": headline[0]["level"]["drift_rel"],
            "shear_strain_reached": headline[0]["case"].get("shear_strain_reached"),
            "shear_stop_reason": headline[0]["case"].get("shear_stop_reason"),
            "n_particles": bed["n_particles"],
            "packing_fraction": bed["packing_fraction"],
        },
        "model": {
            "contact_damping": "Cundall-Strack shear dashpot, damping ratio = the normal "
                               "mode's zeta (|ln e|/sqrt(pi^2+ln^2 e)); 0 = off (legacy)",
            "tangential_damping_match_normal": case["protocol"]["protocol_knots_not_in_spec"].get(
                "tangential_damping_match_normal"),
            "wall_spin_friction": case["protocol"]["protocol_knots_not_in_spec"].get(
                "wall_spin_friction"),
            "sample_mode": case["protocol"]["protocol_knots_not_in_spec"].get("sample_mode"),
            "stationarity_stop": case["protocol"]["protocol_knots_not_in_spec"].get(
                "stationarity_stop"),
            "shear_strain_target": p["shear_strain_target"],
            "shear_strain_max": case["protocol"]["protocol_knots_not_in_spec"].get(
                "shear_strain_max"),
            "stationarity_tol": p["stationarity_tol"],
        },
        "ladder_summary": {
            "n_points": len(results),
            "n_usable": n_usable,
            "n_within_tolerance": sum(1 for r in rows if r["within_tolerance"]),
            "n_pass": sum(1 for r in rows if r["pass"]),
            "n_degenerate": sum(1 for r in results
                                 if not r["level"]["g3_degeneracy"]),
        },
        "rel_error": hrow["abs_rel_error"],
        "tolerance": {"rel_tol": tol, "quantity": "mu_macro"},
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py",
        "artifacts": [
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/case.json",
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/run.py",
            "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/verdict.json",
        ] + [os.path.join(ARTIFACTS_DIR, r["tag"] + ".json")
             for r in results],
        "bench_rows": rows,
        "notes": notes,
    }
    write_verdict(verdict)
    print("\nHEADLINE: mu_macro=%.4f vs ref=%.2f rel_err=%.2f%% => %s"
          % (hrow["got"], ref_mu, hrow["abs_rel_error"] * 100.0,
             verdict["verdict"]))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
