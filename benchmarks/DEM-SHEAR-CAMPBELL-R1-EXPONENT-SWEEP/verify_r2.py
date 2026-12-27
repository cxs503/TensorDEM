#!/usr/bin/env python3
"""Independent round-2 verification driver for DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP.

Mission m35625 (benchmark verification round 2).  The round-2 implementation
(mission m35598) reported PASS with a Bagnold exponent ``n = 1.828`` measured
between the two highest shear rates of the sweep (``[100, 1000] 1/s``).  This
driver

1. re-runs the documented case (spec seed family, default plan) -- ``repro``;
2. replicates the two exponent-defining points on an **independent seed
   family** with the same plan -- ``extra``;
3. runs two supporting checks: a **longer strain window** at the weaker
   (``gdot = 100``) point and a **4x larger system** (``N = 400``, same solid
   fraction) at both points -- ``extra``;
4. recomputes the exponent with code that does not use the benchmark's own
   fitting helpers, propagates seed uncertainty (analytic + bootstrap) and
   writes ``verdict.json`` -- ``analyse``.

Predeclared decision rule (fixed before any number of this round was seen)
--------------------------------------------------------------------------
    PASS  <=>  |n_repro - 2| <= 0.3        (documented repro command)
           AND |n_fresh - 2| <= 0.3        (independent seed family)
           AND the two high-gdot repro points pass the case gates
    otherwise FAIL, with ``fail_stage`` = ``exponent_check`` /
    ``replication_check`` / ``gate_check``.

The reference value (``n_ref = 2.0``: Bagnold 1954, Proc. R. Soc. Lond. A
225:49-63 Eq. (24); Campbell 2002, J. Fluid Mech. 465:261-291) and the
tolerance (``rel_tol = 0.15`` <=> ``|n - 2| <= 0.3``) are read from
``case.json`` and are **not** modified here.  No threshold is tuned after
seeing a result.

Usage
-----
    PYTHONPATH=src python benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/run_verify_r2.sh
    # or stage by stage:
    PYTHONPATH=src python .../verify_r2.py --stage repro   --workers 6
    PYTHONPATH=src python .../verify_r2.py --stage extra   --workers 10
    PYTHONPATH=src python .../verify_r2.py --stage analyse
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import run as bench  # noqa: E402

CASE = "DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP"
MISSION_ID = 35625
ART = REPO / "artifacts" / CASE
BENCH_ART = REPO / "benchmarks" / "artifacts" / CASE
REPRO_OUT = ART / "results.json"
REPRO_VERDICT = ART / "verdict_repro.json"
EXTRA_OUT = ART / "verify_extra.json"
PREV_RESULTS = ART / "results_m35598.json"
ANALYSIS_OUT = ART / "verify_analysis.json"

# --- independent replication design (declared before running) --------------
FRESH_SEED_BASE = 20261225          # different family from the spec seed 20261224
FRESH_SEED_STRIDE = 1299709         # different (prime) stride from the case's 104729
FRESH_N_SEEDS = 4
LONG_WINDOW = {"gdot": 100.0, "strain_total": 5.0, "strain_average_from": 2.0,
               "dt_factor": 0.02, "n_seeds": 2}
FINITE_SIZE = {"n_particles": 400, "gdots": (100.0, 1000.0), "n_seeds": 2}
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261227


# ----------------------------------------------------------------- helpers ---
def _worker(task):
    """Module-level (picklable) worker: one (label, gdot, seed, kwargs) point."""
    label, gdot, seed, kw = task
    p = bench.measure_point(gdot, seed=seed, **kw)
    p["_label"] = label
    return p


def _plan_kwargs(gdot: float) -> dict:
    plan = bench.DEFAULT_PLAN[float(gdot)]
    return {
        "n_particles": bench.N_PARTICLES,
        "solid_fraction": bench.PHI,
        "strain_total": float(plan["strain_total"]),
        "strain_average_from": float(plan["strain_average_from"]),
        "dt_factor": float(plan["dt_factor"]),
    }


def extra_tasks() -> list:
    """Fresh-seed replication + long-window + finite-size tasks."""
    tasks = []
    for g in (100.0, 1000.0):
        kw = _plan_kwargs(g)
        for k in range(FRESH_N_SEEDS):
            tasks.append(("fresh_seeds", g, FRESH_SEED_BASE + FRESH_SEED_STRIDE * k,
                          dict(kw)))
    for k in range(LONG_WINDOW["n_seeds"]):
        tasks.append(("long_window", LONG_WINDOW["gdot"],
                      bench.SEED + 104729 * k,
                      {"n_particles": bench.N_PARTICLES,
                       "solid_fraction": bench.PHI,
                       "strain_total": LONG_WINDOW["strain_total"],
                       "strain_average_from": LONG_WINDOW["strain_average_from"],
                       "dt_factor": LONG_WINDOW["dt_factor"]}))
    for g in FINITE_SIZE["gdots"]:
        kw = _plan_kwargs(g)
        kw["n_particles"] = FINITE_SIZE["n_particles"]
        for k in range(FINITE_SIZE["n_seeds"]):
            tasks.append(("finite_size", g, bench.SEED + 104729 * k, dict(kw)))
    return tasks


def _run_pool(tasks, workers):
    if workers <= 1 or len(tasks) <= 1:
        return [_worker(t) for t in tasks]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        return list(ex.map(_worker, tasks))


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


# ------------------------------------------------------------------ stages ---
def stage_repro(workers: int) -> int:
    """Run the documented repro command (plus a mission-id stamp) as a subprocess."""
    ART.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(HERE / "run.py"),
           "--mission-id", str(MISSION_ID),
           "--workers", str(workers),
           "--out", str(REPRO_OUT),
           "--verdict", str(REPRO_VERDICT)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    print("[REPRO]", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    rc = subprocess.call(cmd, cwd=str(REPO), env=env)
    print(f"[REPRO] exit={rc} wall={time.perf_counter() - t0:.1f}s", flush=True)
    return rc


def stage_extra(workers: int) -> int:
    tasks = extra_tasks()
    print(f"[EXTRA] {len(tasks)} tasks, workers={workers}", flush=True)
    for t in tasks:
        print("   ", t[0], "gdot=", t[1], "seed=", t[2], "N=", t[3]["n_particles"],
              "strain=", t[3]["strain_total"], flush=True)
    t0 = time.perf_counter()
    points = _run_pool(tasks, workers)
    wall = time.perf_counter() - t0
    doc = {
        "case": CASE,
        "mission_id": MISSION_ID,
        "stage": "extra",
        "design": {
            "fresh_seed_base": FRESH_SEED_BASE,
            "fresh_seed_stride": FRESH_SEED_STRIDE,
            "fresh_n_seeds": FRESH_N_SEEDS,
            "long_window": LONG_WINDOW,
            "finite_size": FINITE_SIZE,
        },
        "wall_time_s": wall,
        "points": sorted(points, key=lambda p: (p["_label"], p["gdot"], p["seed"])),
    }
    EXTRA_OUT.parent.mkdir(parents=True, exist_ok=True)
    EXTRA_OUT.write_text(json.dumps(_sanitize(doc), indent=2, allow_nan=False) + "\n")
    print(f"[EXTRA] wrote {EXTRA_OUT} wall={wall:.1f}s", flush=True)
    for p in doc["points"]:
        print(f"[EXTRA] {p['_label']:12s} gdot={p['gdot']:7.1f} seed={p['seed']:9d} "
              f"N={p['n_particles']:4d} tau={p['tau_2d_N_per_m']:12.4f} "
              f"drift={p['steady_drift_fine']:.3f} ovmax={p['max_overlap_ratio']:.4f} "
              f"gates={p['gates']['all']} t={p['runtime_s']:.0f}s", flush=True)
    return 0


# --------------------------------------------------------------- analysis ----
def _n_from_means(tau_lo: float, tau_hi: float, g_lo: float, g_hi: float) -> float:
    """Bagnold exponent n = d ln tau / d ln gdot (two-point log-log slope).

    Deliberately independent of ``bench.local_exponent`` / ``bench.bagnold_exponent``.
    """
    return math.log(tau_hi / tau_lo) / math.log(g_hi / g_lo)


def _group(points, label, gdot, n_particles=bench.N_PARTICLES):
    return [p for p in points
            if p.get("_label") == label and abs(p["gdot"] - gdot) < 1e-9
            and int(p.get("n_particles", bench.N_PARTICLES)) == n_particles]


def _stats(taus):
    a = np.asarray(taus, dtype=float)
    n = len(a)
    mean = float(np.mean(a)) if n else float("nan")
    std = float(np.std(a, ddof=1)) if n > 1 else float("nan")
    sem = std / math.sqrt(n) if n > 1 else float("nan")
    return {"n_seeds": n, "tau_mean": mean, "tau_std": std, "tau_sem": sem,
            "tau_rel_sem": (sem / abs(mean)) if (n > 1 and mean) else float("nan"),
            "tau_values": [float(v) for v in a]}


def _bootstrap_n(lo_taus, hi_taus, g_lo, g_hi, draws=BOOTSTRAP_DRAWS,
                 seed=BOOTSTRAP_SEED):
    lo = np.asarray(lo_taus, dtype=float)
    hi = np.asarray(hi_taus, dtype=float)
    if len(lo) < 2 or len(hi) < 2:
        return None
    rng = np.random.default_rng(seed)
    i_lo = rng.integers(0, len(lo), size=(draws, len(lo)))
    i_hi = rng.integers(0, len(hi), size=(draws, len(hi)))
    m_lo = lo[i_lo].mean(axis=1)
    m_hi = hi[i_hi].mean(axis=1)
    ok = (m_lo > 0) & (m_hi > 0)
    n = np.log(m_hi[ok] / m_lo[ok]) / math.log(g_hi / g_lo)
    return {"draws": int(len(n)),
            "n_mean": float(np.mean(n)),
            "n_std": float(np.std(n, ddof=1)),
            "ci95": [float(np.percentile(n, 2.5)), float(np.percentile(n, 97.5))]}


def _n_block(lo_taus, hi_taus, g_lo, g_hi):
    slo = _stats(lo_taus)
    shi = _stats(hi_taus)
    n = _n_from_means(slo["tau_mean"], shi["tau_mean"], g_lo, g_hi)
    # analytic propagation of the seed standard errors
    var = 0.0
    if slo["n_seeds"] > 1:
        var += (slo["tau_sem"] / slo["tau_mean"]) ** 2
    if shi["n_seeds"] > 1:
        var += (shi["tau_sem"] / shi["tau_mean"]) ** 2
    sigma_n = math.sqrt(var) / math.log(g_hi / g_lo) if var > 0 else float("nan")
    return {
        "n": n,
        "sigma_n_analytic": sigma_n,
        "gdot_lo": g_lo,
        "gdot_hi": g_hi,
        "tau_lo": slo,
        "tau_hi": shi,
        "bootstrap": _bootstrap_n(lo_taus, hi_taus, g_lo, g_hi),
    }


def stage_analyse() -> int:
    case = json.loads((HERE / "case.json").read_text())
    ref_n = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    abs_tol = ref_n * rel_tol

    results = json.loads(REPRO_OUT.read_text())
    extra = json.loads(EXTRA_OUT.read_text())
    prev = json.loads(PREV_RESULTS.read_text()) if PREV_RESULTS.exists() else None

    g_lo, g_hi = 100.0, 1000.0

    # ---- independent recomputation from the raw per-seed runs of the repro ---
    sp = results["seed_points"]
    lo_repro = [p["tau_2d_N_per_m"] for p in sp if abs(p["gdot"] - g_lo) < 1e-9]
    hi_repro = [p["tau_2d_N_per_m"] for p in sp if abs(p["gdot"] - g_hi) < 1e-9]
    repro_block = _n_block(lo_repro, hi_repro, g_lo, g_hi)
    n_repro = repro_block["n"]

    # cross-check against the benchmark's own aggregation
    pts = {round(p["gdot"], 6): p for p in results["points"]}
    n_reported = float(results["analysis"]["n_bagnold_at_highest_gdot"])
    tau_lo_pt = float(pts[round(g_lo, 6)]["tau_2d_N_per_m"])
    tau_hi_pt = float(pts[round(g_hi, 6)]["tau_2d_N_per_m"])
    n_from_points = _n_from_means(tau_lo_pt, tau_hi_pt, g_lo, g_hi)

    # ---- gates of the two exponent-defining points ---------------------------
    gates_lo = pts[round(g_lo, 6)]["gates"]
    gates_hi = pts[round(g_hi, 6)]["gates"]
    gates_ok = bool(gates_lo.get("all")) and bool(gates_hi.get("all"))

    # ---- fresh-seed replication ---------------------------------------------
    ep = extra["points"]
    lo_fresh = [p["tau_2d_N_per_m"] for p in _group(ep, "fresh_seeds", g_lo)]
    hi_fresh = [p["tau_2d_N_per_m"] for p in _group(ep, "fresh_seeds", g_hi)]
    fresh_block = _n_block(lo_fresh, hi_fresh, g_lo, g_hi) if lo_fresh and hi_fresh else None

    # ---- pooled (spec + fresh seeds) ----------------------------------------
    pooled_block = _n_block(lo_repro + lo_fresh, hi_repro + hi_fresh, g_lo, g_hi)

    # ---- long-window / finite-size supporting checks -------------------------
    lo_long = [p["tau_2d_N_per_m"] for p in _group(ep, "long_window", g_lo)]
    long_block = (_n_block(lo_long, hi_repro, g_lo, g_hi) if lo_long else None)
    lo_fs = [p["tau_2d_N_per_m"] for p in _group(ep, "finite_size", g_lo,
                                                 FINITE_SIZE["n_particles"])]
    hi_fs = [p["tau_2d_N_per_m"] for p in _group(ep, "finite_size", g_hi,
                                                 FINITE_SIZE["n_particles"])]
    fs_block = _n_block(lo_fs, hi_fs, g_lo, g_hi) if lo_fs and hi_fs else None

    # ---- determinism of the documented run ----------------------------------
    determinism = None
    if prev is not None:
        prev_map = {(round(p["gdot"], 6), int(p["seed"])): p["tau_2d_N_per_m"]
                    for p in prev["seed_points"]}
        diffs = []
        for p in sp:
            key = (round(p["gdot"], 6), int(p["seed"]))
            if key in prev_map and prev_map[key]:
                diffs.append(abs(p["tau_2d_N_per_m"] - prev_map[key]) / abs(prev_map[key]))
        determinism = {
            "compared_seed_points": len(diffs),
            "max_rel_diff_tau": float(max(diffs)) if diffs else None,
            "bit_identical": bool(diffs) and max(diffs) == 0.0,
            "prev_n_reported": prev["analysis"]["n_bagnold_at_highest_gdot"],
        }

    # ---- predeclared decision ------------------------------------------------
    ok_repro = n_repro is not None and abs(n_repro - ref_n) <= abs_tol
    ok_fresh = fresh_block is not None and abs(fresh_block["n"] - ref_n) <= abs_tol
    passed = bool(ok_repro and ok_fresh and gates_ok)
    if passed:
        fail_stage = None
        failure_reason = None
    elif not gates_ok:
        fail_stage = "gate_check"
        failure_reason = "a high-gdot repro point failed the case gates"
    elif not ok_repro:
        fail_stage = "exponent_check"
        failure_reason = f"|n_repro-2|={abs(n_repro - ref_n):.3f} > {abs_tol}"
    else:
        fail_stage = "replication_check"
        failure_reason = (f"|n_fresh-2|={abs(fresh_block['n'] - ref_n):.3f} > {abs_tol}"
                          if fresh_block else "fresh-seed replication missing")

    rel_err = abs(n_repro - ref_n) / abs(ref_n)

    def _brief(b):
        if b is None:
            return None
        return {
            "n": b["n"],
            "sigma_n_analytic": b["sigma_n_analytic"],
            "ci95_bootstrap": (b["bootstrap"] or {}).get("ci95"),
            "tau_lo_mean": b["tau_lo"]["tau_mean"],
            "tau_hi_mean": b["tau_hi"]["tau_mean"],
            "n_seeds_lo": b["tau_lo"]["n_seeds"],
            "n_seeds_hi": b["tau_hi"]["n_seeds"],
            "rel_sem_lo": b["tau_lo"]["tau_rel_sem"],
            "rel_sem_hi": b["tau_hi"]["tau_rel_sem"],
        }

    headline = (
        f"{'PASS' if passed else 'FAIL'} {CASE}: Bagnold exponent "
        f"n={n_repro:.3f} (repro) / {fresh_block['n']:.3f} (fresh seeds) at the "
        f"highest gdot interval [{g_lo:.0f}, {g_hi:.0f}] 1/s (ref {ref_n:.1f}, "
        f"|n-2|={abs(n_repro - ref_n):.3f} / {abs(fresh_block['n'] - ref_n):.3f} "
        f"<= {abs_tol:.1f})" if fresh_block else
        f"{'PASS' if passed else 'FAIL'} {CASE}: n={n_repro:.3f} vs ref {ref_n:.1f}"
    )

    analysis_doc = {
        "case": CASE,
        "mission_id": MISSION_ID,
        "round": 2,
        "ref_n": ref_n,
        "rel_tol": rel_tol,
        "abs_tol_n": abs_tol,
        "n_repro_independent": n_repro,
        "n_repro_from_aggregated_points": n_from_points,
        "n_repro_reported_by_runner": n_reported,
        "consistent_with_runner": abs(n_repro - n_reported) < 1e-9,
        "repro": _brief(repro_block),
        "fresh_seeds": _brief(fresh_block),
        "pooled": _brief(pooled_block),
        "long_window": _brief(long_block),
        "finite_size_N400": _brief(fs_block),
        "gates_lo": gates_lo,
        "gates_hi": gates_hi,
        "determinism_vs_m35598": determinism,
        "decision": {
            "rule": ("PASS <=> |n_repro-2|<=0.3 AND |n_fresh-2|<=0.3 AND both "
                     "high-gdot repro points pass the case gates (predeclared)"),
            "ok_repro": ok_repro,
            "ok_fresh": ok_fresh,
            "gates_ok": gates_ok,
            "verdict": "PASS" if passed else "FAIL",
            "fail_stage": fail_stage,
            "failure_reason": failure_reason,
        },
    }
    ANALYSIS_OUT.write_text(json.dumps(_sanitize(analysis_doc), indent=2,
                                       allow_nan=False) + "\n")

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": 2,
        "verdict": "PASS" if passed else "FAIL",
        "headline": headline,
        "case": CASE,
        "ref": {
            "bagnold_exponent_inertial": ref_n,
            "quantity": "bagnold_exponent_inertial",
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
        },
        "got": {
            "bagnold_exponent": n_repro,
            "bagnold_exponent_fresh_seeds": fresh_block["n"] if fresh_block else None,
            "bagnold_exponent_pooled_8_seeds": pooled_block["n"],
            "bagnold_exponent_long_window": long_block["n"] if long_block else None,
            "bagnold_exponent_finite_size_N400": fs_block["n"] if fs_block else None,
            "sigma_n_analytic": repro_block["sigma_n_analytic"],
            "ci95_bootstrap": (repro_block["bootstrap"] or {}).get("ci95"),
            "highest_gdot_interval": [g_lo, g_hi],
            "tau_2d_lo_N_per_m": repro_block["tau_lo"]["tau_mean"],
            "tau_2d_hi_N_per_m": repro_block["tau_hi"]["tau_mean"],
            "tau_star_lo": bench.tau_star_of(repro_block["tau_lo"]["tau_mean"], g_lo),
            "tau_star_hi": bench.tau_star_of(repro_block["tau_hi"]["tau_mean"], g_hi),
            "n_seeds_lo": repro_block["tau_lo"]["n_seeds"],
            "n_seeds_hi": repro_block["tau_hi"]["n_seeds"],
            "n_particles": bench.N_PARTICLES,
            "solid_fraction": bench.PHI,
            "kn": bench.K_N,
            "restitution": bench.RESTITUTION,
            "friction": bench.FRICTION,
            "radius_m": bench.RADIUS_M,
            "density_3d": bench.DENSITY_3D,
            "thickness_m": bench.THICKNESS_M,
        },
        "rel_error": {
            "bagnold_exponent": rel_err,
            "bagnold_exponent_fresh_seeds": (
                abs(fresh_block["n"] - ref_n) / abs(ref_n) if fresh_block else None),
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": case["tolerance"]["quantity"],
        },
        "repro_cmd": ("PYTHONPATH=src python "
                      "benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/run.py "
                      "--out artifacts/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/results.json"),
        "verify_cmd": ("PYTHONPATH=src python "
                       "benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/run_verify_r2.sh"),
        "artifacts": [
            "benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/verdict.json",
            "artifacts/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/results.json",
            "artifacts/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/verify_extra.json",
            "artifacts/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/verify_analysis.json",
            "benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/case.json",
            "benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/run.py",
            "benchmarks/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/verify_r2.py",
        ],
        "fail_stage": fail_stage,
        "failure_reason": failure_reason,
        "verification": analysis_doc,
        "notes": (
            "Round-2 independent verification (mission m35625) of the m35598 "
            "implementation. The exponent is recomputed here from the raw "
            "per-seed stresses as n = ln(tau_hi/tau_lo)/ln(gdot_hi/gdot_lo) "
            "between the two highest sweep points [100, 1000] 1/s, without the "
            "benchmark's own fitting helpers. Decision rule predeclared before "
            "running: PASS requires the documented repro run AND an independent "
            "fresh-seed replication (seeds 20261225 + 1299709*k, k=0..3, same "
            "plan) to satisfy |n-2| <= 0.3, and both high-gdot points to pass "
            "the case gates. Reference value 2.0 and tolerance (rel_tol 0.15) "
            "are taken from case.json unchanged; the reference was re-checked "
            "against Bagnold 1954 Eq. (24) (grain-inertia regime tau ~ "
            "rho d^2 gdot^2) and Campbell 2002 JFM 465:261 (inertial branch) "
            "and stands. Declared case deviations inherited from m35598 and "
            "re-verified here: (i) the specification is geometrically "
            "self-contradictory (N=4000 disks in Lx=Ly=20R needs phi=31.4>1), "
            "so the specified cell is honoured with N=100 (phi=pi/4); (ii) the "
            "2-D mapping uses slice thickness = d, sigma = rho*d = 5 kg/m^2; "
            "(iii) frictionless (no friction coefficient in the spec; Bagnold / "
            "Campbell treat frictionless grains); (iv) the sub-100 1/s points "
            "are limited-strain elastic-branch samples and do not enter the "
            "exponent. Supporting checks (long strain window at gdot=100, "
            "N=400 at the same solid fraction) are reported in "
            "artifacts/DEM-SHEAR-CAMPBELL-R1-EXPONENT-SWEEP/verify_analysis.json."
        ),
    }
    for path in (HERE / "verdict.json", BENCH_ART / "verdict.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_sanitize(verdict_doc), indent=2,
                                   allow_nan=False) + "\n")
    print(json.dumps(_sanitize(analysis_doc), indent=2))
    print("[VERDICT]", headline)
    return 0 if passed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("repro", "extra", "analyse", "all"),
                    default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.stage in ("repro", "all"):
        stage_repro(args.workers)
    if args.stage in ("extra", "all"):
        stage_extra(args.workers)
    if args.stage in ("analyse", "all"):
        return stage_analyse()
    return 0


if __name__ == "__main__":
    sys.exit(main())
