#!/usr/bin/env python3
"""BENCH-DEM-SHEAR-CAMPBELL-R3 -- elastic-quasi-static exponent via kappa-similarity.

One-click reproducible benchmark on top of the existing TensorDEM capability
``tensordem.elastic_limit_shear`` (homogeneous Lees-Edwards plane shear of soft
disks, CASE-DEM-SHEAR-CAMPBELL-ELASTIC-LIMIT). It re-runs the design task's
12-point ISO-KAPPA grid (+ 2 seed-noise twins) fresh, then measures:

  * beta = d ln tau* / d ln kappa   (global log-log slope, gated points)
  * n    = 2 (1 - beta)             (shear-rate exponent; the benchmark quantity)
  * P1   iso-kappa collapse spread of tau*
  * P5   seed-noise floor

Reference (pre-declared, never moved)
-------------------------------------
  elastic_quasistatic_exponent n_ref = 0.0
  Campbell (2002) JFM 465:261 abstract: in the elastic-quasi-static regime the
  stresses scale purely elastically, i.e. tau is independent of the shear rate
  => n = 0 (equivalently beta = 1, tau* ~ kappa^1).
  Anchored in benchmarks/case_dem_shear_campbell_elastic_limit/reference_anchors.json.

Verdict rule (pre-declared)
----------------------------
  ref = 0.0 => |got-ref|/|ref| is undefined; compare the ABSOLUTE deviation
  |n - 0| against the 0.15 band. PASS iff |n| <= 0.15 AND the global fit is
  gated (>= 4 gated points spanning >= 3 kappa-decades). FAIL otherwise.

Usage
-----
    python benchmarks/DEM-SHEAR-CAMPBELL-R3/run.py [--force] [--jobs 6]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensordem.elastic_limit_shear import (  # noqa: E402
    ElasticLimitShearCase, simulate_plane_shear)

CASE_JSON = HERE / "case.json"
RUNS = HERE / "runs"
ART = REPO / "artifacts" / "DEM-SHEAR-CAMPBELL-R3"

REF_N = 0.0        # elastic-quasi-static exponent (reference_anchors.json)
ABS_TOL = 0.15     # |n - 0| band (zero-ref rule, pre-declared in case.json)
MIN_GATED_FIT = 4
MIN_GATED_DECADES = 3.0


def _case_for(kn: float, gdot: float, seed: int) -> ElasticLimitShearCase:
    cfg = json.loads(CASE_JSON.read_text())["params"]
    return ElasticLimitShearCase(
        n_particles=cfg["n_particles"], solid_fraction=cfg["phi"], kn=kn,
        shear_rate=gdot, strain_total=cfg["strain_total"],
        strain_average_from=cfg["strain_from"], dt_factor=cfg["dt_factor"],
        seed=seed)


def run_point(spec: dict) -> dict:
    tag = spec["tag"]
    out_path = RUNS / f"{tag}.json"
    if out_path.exists() and not spec.get("force"):
        return json.loads(out_path.read_text())
    case = _case_for(spec["kn"], spec["gdot"], spec.get("seed", 20261112))
    res = simulate_plane_shear(case, verbose=False)
    rec = {
        "tag": tag, "role": spec.get("role", "grid"), "group": spec.get("group"),
        "kn": spec["kn"], "gamma_dot": spec["gdot"], "phi": 0.8,
        "n_particles": 400, "seed": spec.get("seed", 20261112),
        "kappa": res["kappa"], "tau": res["tau"], "pressure": res["pressure"],
        "tau_star": res["tau_star"], "mu_eff": res["mu_eff"], "I": res["I"],
        "coordination": res["coordination"],
        "kinetic_stress_share": res["kinetic_stress_share"],
        "max_overlap_ratio": res["max_overlap_ratio"],
        "mean_overlap_ratio": res["mean_overlap_ratio"],
        "steady_drift_tau": res["steady_drift_tau"],
        "energy_defect": res["energy"]["relative_defect"],
        "gates": res["gates"], "runtime_s": res["runtime_s"],
        "ok_to_analyse": spec.get("role", "grid") != "noise_twin",
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, default=float))
    return rec


def _worker(spec_path: str) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    spec = json.loads(Path(spec_path).read_text())
    rec = run_point(spec)
    return f"{rec['tag']}: tau*={rec['tau_star']:.5g} all={rec['gates']['all']}"


def _loglog_slope(xs, ys):
    x = [math.log(v) for v in xs]
    y = [math.log(v) for v in ys]
    n = len(x)
    if n < 2:
        return None, None
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0.0:
        return None, None
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    # r^2
    ss_res = sum((b - (my + slope * (a - mx))) ** 2 for a, b in zip(x, y))
    ss_tot = sum((b - my) ** 2 for b in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return slope, r2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run even if point exists")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    cfg = json.loads(CASE_JSON.read_text())
    grid = cfg["grid"]
    seed0 = cfg["params"]["seed"]

    # annotate iso-kappa groups
    rows = []
    for s in grid:
        k = _case_for(s["kn"], s["gdot"], seed0).kappa
        rows.append({**s, "kappa_predicted": float(k)})
    for r in rows:
        grp = [x for x in rows if abs(x["kappa_predicted"] - r["kappa_predicted"])
               <= 0.002 * r["kappa_predicted"]]
        r["group"] = min(x["tag"] for x in grp) if len(grp) > 1 else None

    specs = [dict(r) for r in rows]
    twin = next(r for r in rows if r["tag"] == cfg["noise_twins"]["from"])
    for sd in cfg["noise_twins"]["seeds"]:
        specs.append({**twin, "tag": f"{twin['tag']}_seed{sd}", "seed": sd,
                      "role": "noise_twin", "group": None})

    import multiprocessing as mp
    spec_dir = RUNS / "specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in specs:
        if args.force:
            s["force"] = True
        p = spec_dir / f"{s['tag']}.json"
        p.write_text(json.dumps(s))
        paths.append(str(p))
    print(f"launching {len(paths)} points with jobs={args.jobs}", flush=True)
    with mp.Pool(processes=max(1, args.jobs)) as pool:
        for msg in pool.imap_unordered(_worker, paths):
            print("  done " + msg, flush=True)

    # ---- collect -----------------------------------------------------------
    recs = [json.loads((RUNS / f"{s['tag']}.json").read_text()) for s in specs]
    grid_recs = [r for r in recs if r["role"] == "grid"]
    twin_recs = [r for r in recs if r["role"] == "noise_twin"]
    gated = [r for r in grid_recs if r["gates"]["all"]]
    rejected = [{"tag": r["tag"], "gates": r["gates"]} for r in grid_recs
                if not r["gates"]["all"]]

    # ---- global fit: beta = d ln tau* / d ln kappa -------------------------
    beta, r2 = _loglog_slope([r["kappa"] for r in gated],
                             [r["tau_star"] for r in gated])
    n_exp = 2.0 * (1.0 - beta) if beta is not None else None
    kspan = (min(r["kappa"] for r in gated), max(r["kappa"] for r in gated))
    decades = math.log(kspan[1] / kspan[0]) / math.log(10.0)

    # ---- P1 iso-kappa collapse --------------------------------------------
    groups: dict = {}
    for r in gated:
        if r["group"]:
            groups.setdefault(r["group"], []).append(r)
    collapse = []
    for gk, rs in sorted(groups.items(), key=lambda kv: -kv[1][0]["kappa"]):
        ts = [r["tau_star"] for r in rs]
        mean = sum(ts) / len(ts)
        spread = (max(ts) - min(ts)) / mean if mean else 0.0
        collapse.append({"group": gk, "kappa": rs[0]["kappa"], "n_members": len(rs),
                         "tau_star_mean": mean, "spread": spread})
    worst_spread = max((c["spread"] for c in collapse), default=0.0)

    # ---- P5 noise floor ----------------------------------------------------
    noise = None
    if len(twin_recs) >= 2:
        base = next(r for r in grid_recs
                    if r["tag"] == cfg["noise_twins"]["from"])
        ts = [r["tau_star"] for r in twin_recs] + [base["tau_star"]]
        mean = sum(ts) / len(ts)
        var = sum((t - mean) ** 2 for t in ts) / len(ts)
        noise = {"tags": [r["tag"] for r in twin_recs] + [base["tag"]],
                 "tau_star": ts, "relative_std": math.sqrt(var) / mean,
                 "n_seeds": len(ts)}

    # ---- verdict (pre-declared rule) --------------------------------------
    fit_ok = (beta is not None and len(gated) >= MIN_GATED_FIT
              and decades >= MIN_GATED_DECADES)
    abs_err = abs(n_exp - REF_N) if n_exp is not None else None
    verdict = "PASS" if (fit_ok and abs_err is not None
                         and abs_err <= ABS_TOL) else "FAIL"

    result = {
        "code": cfg["code"], "anchor": cfg["anchor"], "round": cfg["round"],
        "mission_id": cfg["mission_id"],
        "n_points": len(grid_recs), "n_gated": len(gated), "rejected": rejected,
        "points": grid_recs,
        "global_fit": {"status": "ok" if beta is not None else "insufficient",
                       "beta": beta, "r2": r2, "n": n_exp,
                       "n_points": len(gated), "kappa_span": list(kspan),
                       "decades": decades,
                       "beta_elastic_ref": 1.0, "beta_inertial_ref": 0.0},
        "P1_collapse": {"groups": collapse, "worst_spread": worst_spread,
                        "verdict": "PASS" if worst_spread <= 0.15 else "FAIL"},
        "P2_beta": {"beta": beta, "ref": 1.0,
                    "verdict": "PASS" if (beta is not None and abs(beta - 1.0) <= 0.15)
                              else "FAIL"},
        "P3_n": {"n": n_exp, "ref": 0.0,
                 "verdict": "PASS" if (n_exp is not None and abs(n_exp) <= 0.15)
                           else "FAIL"},
        "P5_noise": noise,
        "got": {"elastic_quasistatic_exponent": n_exp, "beta": beta},
        "ref": {"elastic_quasistatic_exponent": REF_N},
        "abs_error": abs_err,
        "tolerance": {"rel_tol": 0.15, "quantity": "elastic_quasistatic_exponent",
                      "zero_ref_rule": "absolute |n-0| <= 0.15 (ref=0)"},
        "verdict": verdict,
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "results.json").write_text(json.dumps(result, indent=1, default=float))

    verdict_payload = {
        "mission_id": "m29904", "round": 1, "verdict": verdict,
        "ref": {"elastic_quasistatic_exponent": REF_N,
                "source": "Campbell (2002) JFM 465:261 abstract: elastic-quasi-static "
                          "regime, stresses scale purely elastically => tau independent "
                          "of gdot => n = 0; anchored in "
                          "benchmarks/case_dem_shear_campbell_elastic_limit/"
                          "reference_anchors.json"},
        "got": {"elastic_quasistatic_exponent": n_exp, "beta": beta,
                "n_gated_points": len(gated), "kappa_decades": decades},
        "rel_error": {"elastic_quasistatic_exponent": None,
                      "note": "ref=0 => relative error undefined; absolute deviation "
                              f"|n-0| = {abs_err} compared against the 0.15 band"},
        "abs_error": {"elastic_quasistatic_exponent": abs_err},
        "tolerance": {"rel_tol": 0.15, "quantity": "elastic_quasistatic_exponent",
                      "zero_ref_rule": "absolute |n-0| <= 0.15 (ref=0)"},
        "repro_cmd": "python benchmarks/DEM-SHEAR-CAMPBELL-R3/run.py",
        "artifacts": ["artifacts/DEM-SHEAR-CAMPBELL-R3/results.json",
                      "benchmarks/DEM-SHEAR-CAMPBELL-R3/case.json",
                      "benchmarks/DEM-SHEAR-CAMPBELL-R3/run.py",
                      "benchmarks/DEM-SHEAR-CAMPBELL-R3/runs/"],
        "notes": "",
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_payload, indent=1))

    print(f"\nn_gated={len(gated)}/{len(grid_recs)} beta={beta} n={n_exp} "
          f"decades={decades:.2f} worst_spread={worst_spread:.4f} "
          f"abs_err={abs_err} -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
