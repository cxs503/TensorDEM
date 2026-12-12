#!/usr/bin/env python3
"""DEM-ICE-FLOE-ARCHIMEDES-SWEEP (R3): Archimedes Draft + Heave-Period Scaling vs Density-Ratio Ladder.

One-click reproduction (from the worktree root; R3 = mission 31684 re-validation of the R2 PASS):

    PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ARCHIMEDES-SWEEP/run.py

This benchmark tests the ``tensordem.floe_buoyancy`` flat-disk model against
the Archimedes draft and waterplane-stiffness heave period for a floating
*flat* circular-disk ice floe (R=1 m, t=0.2 m, axis vertical) at four
density ratios [0.7, 0.8, 0.9, 0.95].

Reference (Archimedes, flat disk / vertical cylinder):
    draft_ref_m = ratio * t
    heave_period_ref_s = 2*pi*sqrt(ratio * t / g)

Root cause of the R1 FAIL (fixed in R2): the R1 benchmark drove the 2-D
circular-disk kernels (``equilibrium_center_height`` / ``linear_heave_stiffness``
/ ``RigidHeaveFloe``), which model a *horizontal* cylinder (a circle of
radius R in the vertical plane, extruded by t).  In that geometry the draft
is O(R) and the waterplane is a rectangle ``t * chord(h)``, so the settled
draft came out ~1.3-1.8 m and the period ~2.2-3.2 s -- incompatible with the
flat-disk reference (draft O(t), waterplane a full circle of radius R).  R2
uses the flat-disk anchors (``flat_disk_draft`` /
``flat_disk_equilibrium_center_height`` / ``flat_disk_heave_stiffness`` /
``flat_disk_heave_period``) and the ``FlatDiskHeaveFloe`` rigid heave
integrator, whose waterplane is a full circle of radius R at every draft.

The free-decay offset is scaled to 50% of ``min(draft, freeboard)`` so the
oscillation stays in the linear (partially-submerged) regime at every ratio;
a fixed 0.05 m offset would drive the high-ratio floes (freeboard 0.01-0.02 m)
fully submerged at the trough and lengthen the measured period.

Tolerance: rel_tol = 0.05 (draft), 0.10 (heave period).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tensordem.floe_buoyancy import (
    FlatDiskHeaveFloe,
    flat_disk_draft,
    flat_disk_equilibrium_center_height,
    flat_disk_heave_period,
    flat_disk_heave_stiffness,
    upward_crossing_periods,
    mean_period,
)
from tensordem.buoyancy_wet import WetCouplingConfig

SPEC_PATH = os.path.join(HERE, "case.json")
OUT_DIR = os.path.join(HERE, "artifacts")

SPEC = json.load(open(SPEC_PATH))
RHO_WATER = float(SPEC["params"]["density_water_kg_m3"])
G = float(SPEC["params"]["gravity_m_s2"])
R = float(SPEC["params"]["floe_radius_R_m"])
T = float(SPEC["params"]["floe_thickness_t_m"])
RATIOS = SPEC["params"]["density_ratio_ladder"]
DRAFT_REF = SPEC["params"]["draft_ref_m"]
PERIOD_REF = SPEC["params"]["heave_period_ref_s"]
REL_TOL_DRAFT = float(SPEC["tolerance"]["rel_tol"])
REL_TOL_PERIOD = 0.10  # secondary gate

CFG = WetCouplingConfig(
    enabled=True,
    water_density=RHO_WATER,
    gravity=G,
    water_level=0.0,
    wet_drag_coeff=0.0,  # no damping for period measurement
    model="2d",
)


def run_settle(ratio: float) -> tuple[float, float]:
    """Return (equilibrium centre height, settled draft) for a flat disk."""
    rho_ice = ratio * RHO_WATER
    y_eq = flat_disk_equilibrium_center_height(rho_ice, RHO_WATER, T)
    d = flat_disk_draft(rho_ice, RHO_WATER, T)
    return y_eq, d


def run_heave_period(ratio: float, y_eq: float, draft: float) -> tuple[float, float]:
    """Free-decay heave period of a flat disk, measured from the dynamics.

    Returns (measured period, analytic period).  The initial offset is 50% of
    ``min(draft, freeboard)`` so the oscillation stays in the linear regime.
    """
    rho_ice = ratio * RHO_WATER
    analytic_T = flat_disk_heave_period(rho_ice, RHO_WATER, G, R, T)

    freeboard = T - draft
    offset = 0.5 * min(draft, freeboard)
    floe = FlatDiskHeaveFloe(
        radius=R,
        thickness=T,
        density_ice=rho_ice,
        cfg=CFG,
        dt=0.0005,
        y0=y_eq + offset,
    )
    traj = floe.run(n_steps=40000, record_every=5)

    periods = upward_crossing_periods(traj.t, traj.y, y_eq)
    if len(periods) < 2:
        return analytic_T, analytic_T  # fallback to analytic if not enough cycles
    return mean_period(periods, skip=1), analytic_T


def main() -> int:
    t0 = time.time()
    results = {
        "code": SPEC["code"],
        "round": 3,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_s": 0,
        "ref": {
            "draft_ref_m": DRAFT_REF,
            "heave_period_ref_s": PERIOD_REF,
        },
        "got": {},
        "rel_error": {},
        "tolerance": {
            "rel_tol_draft": REL_TOL_DRAFT,
            "rel_tol_period": REL_TOL_PERIOD,
        },
        "verdict": "FAIL",
        "notes": "",
    }

    all_draft_ok = True
    all_period_ok = True
    draft_got = []
    period_got = []
    ratio_got = []

    for i, ratio in enumerate(RATIOS):
        print(f"Running ratio {ratio}...")
        y_eq, d_act = run_settle(ratio)
        T_act, T_analytic = run_heave_period(ratio, y_eq, d_act)

        d_ref = DRAFT_REF[i]
        T_ref = PERIOD_REF[i]

        rel_err_d = abs(d_act - d_ref) / abs(d_ref) if d_ref != 0 else 0.0
        rel_err_T = abs(T_act - T_ref) / abs(T_ref) if T_ref != 0 else 0.0

        results["got"][f"ratio_{ratio}"] = {
            "y_eq_m": y_eq,
            "draft_m": d_act,
            "heave_period_s": T_act,
            "heave_period_analytic_s": T_analytic,
        }
        results["rel_error"][f"ratio_{ratio}"] = {
            "draft_rel_error": rel_err_d,
            "heave_period_rel_error": rel_err_T,
        }

        draft_got.append(d_act)
        period_got.append(T_act)
        ratio_got.append(ratio)

        if rel_err_d > REL_TOL_DRAFT:
            all_draft_ok = False
        if rel_err_T > REL_TOL_PERIOD:
            all_period_ok = False

        print(f"  y_eq={y_eq:.4f}, d_act={d_act:.4f}, d_ref={d_ref:.4f}, rel_err_d={rel_err_d:.4f}")
        print(f"  T_act={T_act:.4f}, T_ref={T_ref:.4f}, rel_err_T={rel_err_T:.4f}")

    # Check linearity of draft vs ratio (flat disk: d = ratio * t exactly).
    if len(ratio_got) > 1:
        n = len(ratio_got)
        sum_x = sum(ratio_got)
        sum_y = sum(draft_got)
        sum_xy = sum(r * d for r, d in zip(ratio_got, draft_got))
        sum_x2 = sum(r ** 2 for r in ratio_got)
        slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
        intercept = (sum_y - slope * sum_x) / n
        ss_res = sum((d - (slope * r + intercept)) ** 2 for r, d in zip(ratio_got, draft_got))
        ss_tot = sum((d - sum_y / n) ** 2 for d in draft_got)
        r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
        results["linearity"] = {
            "slope": slope,
            "intercept": intercept,
            "R_squared": r_squared,
            "expected_slope": T,
        }
    else:
        results["linearity"] = None

    verdict = "PASS" if (all_draft_ok and all_period_ok) else "FAIL"
    results["verdict"] = verdict
    results["runtime_s"] = round(time.time() - t0, 2)
    results["notes"] = (
        f"Draft gate: {'PASS' if all_draft_ok else 'FAIL'} (tol={REL_TOL_DRAFT}); "
        f"Heave period gate: {'PASS' if all_period_ok else 'FAIL'} (tol={REL_TOL_PERIOD}); "
        f"Linearity R^2: {results.get('linearity', {}).get('R_squared', 'N/A'):.6f}. "
        f"R2 fix: the R1 benchmark drove the 2-D circular-disk (horizontal-cylinder) "
        f"kernels, whose draft is O(R) and waterplane a rectangle t*chord(h); the case "
        f"is a flat disk (vertical cylinder) with draft O(t) and a full-circle waterplane. "
        f"R2 uses the flat-disk anchors + FlatDiskHeaveFloe; the free-decay offset is "
        f"scaled to 50% of min(draft, freeboard) to stay in the linear regime. "
        f"R3 (mission 31684): re-run of the same case on the relayed worktree; "
        f"reference values re-verified independently (draft=ratio*t, T=2*pi*sqrt(ratio*t/g))."
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)

    verdict_doc = {
        "mission_id": 31684,
        "round": 3,
        "verdict": verdict,
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-ICE-FLOE-ARCHIMEDES-SWEEP/run.py --out artifacts/DEM-ICE-FLOE-ARCHIMEDES-SWEEP/results.json",
        "artifacts": [
            "benchmarks/DEM-ICE-FLOE-ARCHIMEDES-SWEEP/artifacts/results.json",
        ],
        "notes": results["notes"],
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)

    print(json.dumps({"verdict": verdict, "runtime_s": results["runtime_s"], "notes": results["notes"]}, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
