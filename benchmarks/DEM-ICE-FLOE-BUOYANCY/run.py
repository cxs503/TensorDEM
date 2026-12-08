#!/usr/bin/env python3
"""DEM-ICE-FLOE-BUOYANCY (R1): floating ice floe buoyancy and draft.

One-click reproduction (from the worktree root):

    python benchmarks/DEM-ICE-FLOE-BUOYANCY/run.py

Reuses the existing TensorDEM capability
``tensordem.polyhedron_floe3d.h1_cases.buoyancy_equilibrium_case`` -- the same
case the registered suggested_command
``benchmarks/h1_broken_ice_dem/run_validation.py --cases buoyancy`` drives.
No new solver code is introduced.

Reference (Archimedes, docs/H1_BROKEN_ICE_DEM.md), density ratio r = 0.9:

    draft_fraction   = r     = 0.9
    freeboard_frac   = 1 - r = 0.1

Tolerance: rel_tol = 0.05 (spec declares it on freeboard_fraction; applied to
both quantities).

Note on the spec params: the registered suggested_command runs the case with
the repo default densities (917/1025 = 0.8946), which does NOT match the spec
density_ratio = 0.9.  Per the spec params this runner therefore sets
rho_ice/rho_water = 0.9 exactly (rho_water = 1025, rho_ice = 922.5).  The spec
dt/steps (1e-4 / 1000 -> 0.1 s) are shorter than one heave period (~0.65 s) and
cannot settle; they are run as a fixed-budget sensitivity variant, while the
verdict is based on the settle-criterion run (the suggested_command mechanism).
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from tensordem.polyhedron_floe3d.h1_cases import buoyancy_equilibrium_case  # noqa: E402

SPEC_PATH = os.path.join(HERE, "case.json")
OUT_DIR = os.path.join(HERE, "artifacts")

RHO_WATER = 1025.0
SPEC = json.load(open(SPEC_PATH))
RHO_ICE = float(SPEC["params"]["density_ratio"]) * RHO_WATER  # 922.5 -> ratio 0.9
REL_TOL = float(SPEC["tolerance"]["rel_tol"])
REF = {r["quantity"]: float(r["value"]) for r in SPEC["ref"]}


def run_case(dt: float, max_steps: int, label: str) -> dict:
    """Run the existing buoyancy case and reduce it to the spec quantities."""
    res = buoyancy_equilibrium_case(
        rho_ice=RHO_ICE, rho_water=RHO_WATER,
        dt=dt, max_steps=max_steps,
        gravity=float(SPEC["params"]["gravity"]),
        label=label,
    )
    frac = float(res["got"]["submerged_fraction"])
    thickness = float(res["setup"]["thickness_m"])
    draft_frac = float(res["got"]["draft_m"]) / thickness
    freeboard = 1.0 - frac
    got = {
        "freeboard_fraction": freeboard,
        "draft_fraction": draft_frac,
        "submerged_fraction": frac,
        "draft_m": float(res["got"]["draft_m"]),
        "z_centroid_settled_m": float(res["got"]["z_centroid_settled_m"]),
        "steps": int(res["got"]["steps"]),
        "sim_time_s": float(res["got"]["sim_time_s"]),
        "settled": res["got"]["settled"],
        "settle_std": float(res["got"]["submerged_fraction_std_settled"]),
    }
    rel_err = {
        "freeboard_fraction": abs(got["freeboard_fraction"] - REF["freeboard_fraction"])
                              / abs(REF["freeboard_fraction"]),
        "draft_fraction": abs(got["draft_fraction"] - REF["draft_fraction"])
                          / abs(REF["draft_fraction"]),
    }
    return {"case": res, "got": got, "rel_error": rel_err,
            "passed": got["settled"] and all(v <= REL_TOL for v in rel_err.values())}


def main() -> int:
    t0 = time.time()
    # primary: settle-criterion run (the suggested_command mechanism), spec ratio
    primary = run_case(dt=5.0e-4, max_steps=6000, label="primary")
    # sensitivity 1: finer dt, same settle criterion
    fine = run_case(dt=2.5e-4, max_steps=12000, label="dt_fine")
    # sensitivity 2: the spec's own fixed budget (dt=1e-4, steps=1000, no settle)
    spec_budget = run_case(dt=float(SPEC["params"]["dt"]),
                           max_steps=int(SPEC["params"]["steps"]),
                           label="spec_budget")

    ok = all(profile["passed"] for profile in (primary, fine, spec_budget))
    verdict = "PASS" if ok else "FAIL"

    results = {
        "code": SPEC["code"],
        "round": 1,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_s": round(time.time() - t0, 2),
        "ref": REF,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "freeboard_fraction"},
        "density_ratio_used": RHO_ICE / RHO_WATER,
        "primary": {k: primary[k] for k in ("got", "rel_error", "passed")},
        "sensitivity": {
            "dt_fine": {k: fine[k] for k in ("got", "rel_error", "passed")},
            "spec_budget_dt1e-4_steps1000": {k: spec_budget[k] for k in ("got", "rel_error", "passed")},
        },
        "verdict": verdict,
        "full_case_trees": {
            "primary": primary["case"],
            "dt_fine": fine["case"],
            "spec_budget": spec_budget["case"],
        },
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)

    verdict_doc = {
        "mission_id": 29767,
        "round": 1,
        "verdict": verdict,
        "ref": REF,
        "got": primary["got"],
        "rel_error": primary["rel_error"],
        "tolerance": {"rel_tol": REL_TOL, "quantity": "freeboard_fraction"},
        "repro_cmd": "python benchmarks/DEM-ICE-FLOE-BUOYANCY/run.py",
        "artifacts": [
            "benchmarks/DEM-ICE-FLOE-BUOYANCY/artifacts/results.json",
            "benchmarks/DEM-ICE-FLOE-BUOYANCY/artifacts/relaxation.png",
        ],
        "notes": (
            "Ref checked: Archimedes, ratio 0.9 -> draft 0.9 / freeboard 0.1 "
            "(docs/H1_BROKEN_ICE_DEM.md); spec values confirmed correct. "
            "Spec density_ratio=0.9 enforced exactly (rho 922.5/1025); the "
            "suggested_command's repo defaults (917/1025=0.8946) would give a "
            "5.4% freeboard error vs the spec ref and were therefore not used. "
            "Spec dt/steps (1e-4/1000 = 0.1 s) < one heave period (~0.65 s): "
            "the registered budget must also reach equilibrium for an overall PASS."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)

    print(json.dumps({"verdict": verdict, "rel_error": primary["rel_error"],
                      "runtime_s": results["runtime_s"]}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
