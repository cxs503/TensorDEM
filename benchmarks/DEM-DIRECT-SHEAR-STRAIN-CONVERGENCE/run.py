#!/usr/bin/env python
"""Entry point for the DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE benchmark
(m35218, round 2).

Runs the strain sweep (0.05, 0.1, 0.2, 0.3, 0.5) on the
``tensordem.shear_cell`` direct-shear device (HCP bed + gravity settle,
stress-servo platen, rough floor/platen, frictionless side walls) and
measures the macroscopic friction ``mu_macro = tau/sigma_n`` at each
shear strain.  The headline quantity is the critical-state value
``mu_macro(0.5)`` compared against the GDR MiDi quasi-static dense-sphere
anchor ``0.38`` (band 0.36-0.40), ``rel_tol = 10 %``.

Protocol (Yoon 2007 method, per case spec):
  * the bed is prepared ONCE (deterministic HCP fill + gravity settle,
    seed 20261224) and reused for every strain point (controlled variable);
  * each strain point is an independent shear test that stops exactly at
    its target strain (``stationarity_stop=False``);
  * ``mu_macro(s)`` is the device's own steady-window average (last 50 %
    of the path to ``s``).

Machine gates:
  G1 validity:      every run has the platen in contact (device ``valid``)
  G2 reference:     |mu_macro(0.5) - 0.38| / 0.38 <= 0.10
  G3 convergence:   |mu_macro(0.5) - mu_macro(0.3)| < 0.02
                    AND mu_macro(0.5) in [0.36, 0.40]

PASS = G1 AND G2 AND G3.

Usage:
    python benchmarks/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/run.py \
        --out artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE
    python benchmarks/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/run.py --quick
        # local smoke test: ~250-particle bed, sweep [0.1, 0.5]
"""
import argparse
import json
import os
import sys
import time

BENCHMARK_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "..", ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np  # noqa: E402

from dataclasses import replace  # noqa: E402

from tensordem.granular3d_core import hcp_positions_in_box  # noqa: E402
from tensordem.shear_cell import (  # noqa: E402
    ShearCellCase,
    prepare_bed,
    simulate_shear_cell,
)

REF_MU = 0.38
REF_BAND = (0.36, 0.40)
REL_TOL = 0.10
GATE_DELTA = 0.02

# fixed device geometry (m30408/m30521 proven box; fill_height solved for n)
RADIUS = 0.005
DENSITY = 2500.0
BOX_WIDTH = 0.08
BOX_DEPTH = 0.064
KN = 1.0e5
KT_RATIO = 0.5
RESTITUTION = 0.3
MU_ROLLING = 0.05
SHEAR_VELOCITY = 0.05


def solve_fill_height(target_n: int, seed: int, tol: float = 0.02) -> tuple[float, int]:
    """Bisect fill_height so the HCP fill holds target_n within +/-tol."""
    def count(h: float) -> int:
        return len(hcp_positions_in_box(
            RADIUS, BOX_WIDTH, BOX_DEPTH, h,
            packing_gap=0.02, jitter=0.01, seed=seed, margin=0.2 * RADIUS))

    lo, hi = 0.02, 0.40
    n_lo, n_hi = count(lo), count(hi)
    if not (n_lo <= target_n <= n_hi):
        raise RuntimeError(
            "target_n=%d outside achievable range [%d, %d]" % (target_n, n_lo, n_hi))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        n_mid = count(mid)
        if abs(n_mid - target_n) <= tol * target_n:
            return mid, n_mid
        if n_mid < target_n:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    return mid, count(mid)


def build_case(spec: dict, strain_target: float, fill_height: float) -> ShearCellCase:
    p = spec["params"]
    return ShearCellCase(
        radius=RADIUS,
        density=DENSITY,
        mu=float(p["mu_p"]),
        mu_rolling=MU_ROLLING,
        restitution=RESTITUTION,
        kn=KN,
        kt_ratio=KT_RATIO,
        gravity=9.81,
        species="glass_bead",
        box_width=BOX_WIDTH,
        box_depth=BOX_DEPTH,
        fill_height=fill_height,
        packing_gap=0.02,
        jitter=0.01,
        seed=int(p["seed"]),
        settle_time=0.02,
        settle_max_time=0.80,
        consol_time=0.03,
        normal_stress=float(p["sigma_n_Pa"]),
        shear_velocity=SHEAR_VELOCITY,
        shear_strain_target=float(strain_target),
        wall_mu=0.0,
        floor_mu=None,      # None -> mu (rough floor)
        platen_mu=None,      # None -> mu (rough platen)
        sample_every=25,
        tangential_damping_match_normal=True,   # m30408 Cundall-Strack model
        wall_spin_friction=False,
        sample_mode="block",
        stationarity_stop=False,   # sweep semantics: stop exactly at target
        stationarity_tol=None,
    )


def run_sweep(spec: dict, strains: list[float], target_n: int,
              out_dir: str) -> dict:
    seed = int(spec["params"]["seed"])
    fill_height, n_fill = solve_fill_height(target_n, seed)
    base = build_case(spec, strains[-1], fill_height)
    print("[run] fill_height=%.5f m -> HCP fill n=%d (target %d)"
          % (fill_height, n_fill, target_n), flush=True)

    t0 = time.time()
    bed = prepare_bed(base)
    t_bed = time.time() - t0
    print("[run] bed prepared: n=%d, packing_fraction=%.4f, steps=%d, %.1f s"
          % (bed["n_particles"], bed["packing_fraction"], bed["steps"], t_bed),
          flush=True)

    points = []
    for s in strains:
        case = replace(base, shear_strain_target=float(s))
        t0 = time.time()
        res = simulate_shear_cell(case, bed=bed)
        wall = time.time() - t0
        pt = {
            "strain_target": float(s),
            "strain_reached": res["shear_strain_reached"],
            "mu_macro": res["mu_macro"],
            "tau_pa": res["shear_stress"],
            "sigma_pa": res["normal_stress_measured"],
            "tau_sem_pa": res["shear_stress_sem"],
            "sigma_sem_pa": res["normal_stress_sem"],
            "valid": res["valid"],
            "invalid_reason": res["invalid_reason"],
            "drift_rel": res["shear_stress_drift_rel"],
            "r_squared": res["r_squared"],
            "inertial_number": res["inertial_number"],
            "shear_rate_actual": res["shear_rate_actual"],
            "n_particles": res["n_particles"],
            "total_steps": res["total_steps"],
            "wall_time_s": wall,
            "stop_reason": res["shear_stop_reason"],
        }
        points.append(pt)
        print("[run] strain=%.2f  mu_macro=%.4f  tau=%.1f Pa  sigma=%.1f Pa  "
              "valid=%s  drift=%.3f  %.1f s"
              % (s, pt["mu_macro"], pt["tau_pa"], pt["sigma_pa"],
                 pt["valid"], pt["drift_rel"], wall), flush=True)
        # keep the raw histories of the largest-strain run for the report
        if s == strains[-1]:
            pt["strain_hist_m"] = res["shear_strain_history"]
            pt["tau_hist_pa"] = res["shear_stress_history"]
            pt["sigma_hist_pa"] = res["normal_stress_history"]

    mu = {p["strain_target"]: p["mu_macro"] for p in points}
    all_valid = all(p["valid"] for p in points)
    mu_cs = mu[strains[-1]]
    rel_error = abs(mu_cs - REF_MU) / REF_MU if mu_cs == mu_cs else float("nan")
    gate_conv = (abs(mu[strains[-1]] - mu[0.3]) < GATE_DELTA
                 and REF_BAND[0] <= mu[strains[-1]] <= REF_BAND[1])
    verdict = "PASS" if (all_valid and rel_error <= REL_TOL and gate_conv) else "FAIL"

    return {
        "case_code": spec["code"],
        "mission_id": spec.get("mission_id"),
        "round": spec.get("round"),
        "seed": seed,
        "geometry": {
            "radius_m": RADIUS, "density_kg_m3": DENSITY,
            "box_width_m": BOX_WIDTH, "box_depth_m": BOX_DEPTH,
            "fill_height_m": fill_height, "kn_N_m": KN,
            "kt_over_kn": KT_RATIO, "restitution": RESTITUTION,
            "mu_rolling": MU_ROLLING, "shear_velocity_m_s": SHEAR_VELOCITY,
        },
        "bed": {
            "n_particles": bed["n_particles"],
            "n_fill_hcp": n_fill,
            "packing_fraction": bed["packing_fraction"],
            "prep_steps": bed["steps"],
            "prep_wall_time_s": t_bed,
        },
        "points": points,
        "mu_macro_vs_strain": mu,
        "headline": {
            "mu_macro_critical_state": mu_cs,
            "ref": REF_MU,
            "ref_band": list(REF_BAND),
            "rel_error": rel_error,
            "rel_tol": REL_TOL,
            "gate_convergence": bool(gate_conv),
            "gate_delta": GATE_DELTA,
            "all_runs_valid": bool(all_valid),
        },
        "verdict": verdict,
    }


def make_figures(results: dict, out_dir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    strains = [p["strain_target"] for p in results["points"]]
    mus = [p["mu_macro"] for p in results["points"]]

    # fig 1: mu_macro vs strain with GDR MiDi band
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
    ax.axhspan(REF_BAND[0], REF_BAND[1], color="seagreen", alpha=0.18,
               label="GDR MiDi quasi-static band 0.36-0.40")
    ax.axhline(REF_MU, color="seagreen", ls="--", lw=1.2, label="ref 0.38")
    ax.axhspan(REF_MU * (1 - REL_TOL), REF_MU * (1 + REL_TOL),
               color="orange", alpha=0.10, label="rel_tol 10% band")
    ax.plot(strains, mus, "o-", color="navy", lw=1.6, ms=6,
            label="DEM mu_macro (this work)")
    for s, m in zip(strains, mus):
        ax.annotate("%.3f" % m, (s, m), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    ax.set_xlabel("shear strain $\\gamma$ (-)")
    ax.set_ylabel("$\\mu_{macro}=\\tau/\\sigma_n$ (-)")
    ax.set_title("Direct shear: macroscopic friction vs shear strain\n"
                 "(mu_p=0.5, sigma_n=4000 Pa, n=%d, seed=%d)"
                 % (results["bed"]["n_particles"], results["seed"]))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    p1 = os.path.join(out_dir, "fig_mu_vs_strain.png")
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    figs.append(p1)

    # fig 2: traction history of the largest-strain run
    last = results["points"][-1]
    if "strain_hist_m" in last:
        fh = results["geometry"]["fill_height_m"]
        g = np.asarray(last["strain_hist_m"]) / fh
        tau = np.asarray(last["tau_hist_pa"])
        sig = np.asarray(last["sigma_hist_pa"])
        ok = (sig > 0) & np.isfinite(tau) & np.isfinite(sig)
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=140)
        ax.plot(g[ok], tau[ok] / sig[ok], "-", color="navy", lw=0.8,
                alpha=0.8, label="tau/sigma history (block-averaged)")
        ax.axhspan(REF_BAND[0], REF_BAND[1], color="seagreen", alpha=0.18,
                   label="GDR MiDi band 0.36-0.40")
        ax.axhline(REF_MU, color="seagreen", ls="--", lw=1.2, label="ref 0.38")
        ax.set_xlabel("shear strain $\\gamma$ (-)")
        ax.set_ylabel("$\\tau/\\sigma_n$ (-)")
        ax.set_title("Traction history, run to strain %.2f" % last["strain_target"])
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        p2 = os.path.join(out_dir, "fig_traction_history.png")
        fig.tight_layout()
        fig.savefig(p2)
        plt.close(fig)
        figs.append(p2)
    return figs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",
                    default="artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE")
    ap.add_argument("--quick", action="store_true",
                    help="local smoke test: ~250-particle bed, sweep [0.1, 0.5]")
    args = ap.parse_args()

    out_dir = args.out
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(REPO_ROOT, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(BENCHMARK_DIR, "case.json")) as f:
        spec = json.load(f)

    if args.quick:
        strains, target_n = [0.1, 0.5], 250
    else:
        strains, target_n = spec["params"]["strain_sweep"], spec["params"]["n_particles"]

    t_start = time.time()
    results = run_sweep(spec, strains, target_n, out_dir)
    results["quick"] = bool(args.quick)
    results["total_wall_time_s"] = time.time() - t_start

    # results.json = zero-hand-copy source of every reported number
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    h = results["headline"]
    verdict_doc = {
        "mission_id": 35218,
        "round": 2,
        "verdict": results["verdict"],
        "ref": {
            "mu_macro_critical_state": {
                "value": REF_MU,
                "unit": "dimensionless",
                "band": list(REF_BAND),
                "source": ("GDR MiDi, Eur. Phys. J. E 14, 341 (2004); "
                           "Jop, Forterre & Pouliquen, Nature 441, 727 (2006): "
                           "quasi-static effective friction of dense packed spheres"),
                "locator": ("GDR MiDi 2004 (band 0.36-0.40); calibration method "
                            "per Yoon 2007, Int. J. Rock Mech. Min. Sci. 44(1):99-106"),
                "quantity": "mu_macro_critical_state",
            }
        },
        "got": {
            "mu_macro_critical_state": h["mu_macro_critical_state"],
            "mu_macro_vs_strain": results["mu_macro_vs_strain"],
            "n_particles": results["bed"]["n_particles"],
            "packing_fraction": results["bed"]["packing_fraction"],
            "all_runs_valid": h["all_runs_valid"],
        },
        "rel_error": {
            "mu_macro_critical_state": h["rel_error"],
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "mu_macro_critical_state",
        },
        "gates": {
            "G1_all_runs_valid": h["all_runs_valid"],
            "G2_rel_error_le_tol": bool(h["rel_error"] <= REL_TOL),
            "G3_convergence_gate": h["gate_convergence"],
        },
        "repro_cmd": ("python benchmarks/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/run.py "
                      "--out artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE"),
        "artifacts": [
            "artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/results.json",
            "artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/fig_mu_vs_strain.png",
            "artifacts/DEM-DIRECT-SHEAR-STRAIN-CONVERGENCE/fig_traction_history.png",
        ],
        "notes": "",
    }
    for p in results["points"]:
        if not p["valid"]:
            verdict_doc["notes"] += ("run strain=%.2f invalid: %s; "
                                      % (p["strain_target"], p["invalid_reason"]))
    with open(os.path.join(out_dir, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)
    with open(os.path.join(BENCHMARK_DIR, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)

    figs = make_figures(results, out_dir)
    print("[run] verdict=%s  mu_cs=%.4f  rel_err=%.4f  gate=%s  valid=%s"
          % (results["verdict"], h["mu_macro_critical_state"], h["rel_error"],
             h["gate_convergence"], h["all_runs_valid"]), flush=True)
    print("[run] figures: %s" % figs, flush=True)
    print("[run] total wall time %.1f s" % results["total_wall_time_s"], flush=True)

    # log-recoverable summary (fallback if the return package is lost):
    # headline + per-point table + downsampled traction history of the last run
    last = results["points"][-1]
    slim = {
        "verdict": results["verdict"],
        "quick": results["quick"],
        "seed": results["seed"],
        "bed": results["bed"],
        "geometry": results["geometry"],
        "headline": h,
        "points": [{k: v for k, v in pt.items()
                    if k not in ("strain_hist_m", "tau_hist_pa", "sigma_hist_pa")}
                   for pt in results["points"]],
        "history_last_run": {
            "strain": list(np.asarray(last.get("strain_hist_m", []))[::10]),
            "tau_pa": list(np.asarray(last.get("tau_hist_pa", []))[::10]),
            "sigma_pa": list(np.asarray(last.get("sigma_hist_pa", []))[::10]),
        },
        "total_wall_time_s": results["total_wall_time_s"],
    }
    print("[RESULT_JSON] " + json.dumps(slim), flush=True)


if __name__ == "__main__":
    main()
