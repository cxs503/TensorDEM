#!/usr/bin/env python
"""Merge the 5 per-angle R3 results into results.json + verdict.json.

Each per-angle file (r3_angle_<theta>.json) is a full run.py output for a
single inclination.  This script extracts the per_angle entry from each,
sorts by angle, and recomputes the classification / got / rel_error /
verdict with the SAME logic as run.py (zero hand-copying).

The binding acceptance gate (task spec) is rel_error <= rel_tol where
got = midpoint of the measured transition bracket
[largest_resting, smallest_sliding].  The strict-containment flag
(max(rest) < ref < min(slide)) is also reported for transparency; it is
False by construction here because the reference angle 26.565 deg is
itself a sweep point (classified 'sliding'), so it sits on the bracket
boundary rather than strictly inside it.

Usage:
    python merge_r3.py --artifacts-dir <dir> --mission-id 31248 --round 3
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdict-out", required=True)
    ap.add_argument("--mission-id", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--job-id", default="")
    args = ap.parse_args()

    with open(args.case) as fh:
        case = json.load(fh)
    p = case["params"]
    mu_wall = float(p["wall_friction_mu"])
    ref_spec = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])

    # --- collect per-angle entries (zero hand-copy) ------------------------
    files = sorted(glob.glob(os.path.join(args.artifacts_dir, "r3_angle_*.json")))
    if len(files) != 5:
        print(f"ERROR: expected 5 per-angle files, found {len(files)}: {files}")
        return 1
    per_angle = []
    for f in files:
        with open(f) as fh:
            r = json.load(fh)
        if len(r["per_angle"]) != 1:
            print(f"ERROR: {f} has {len(r['per_angle'])} per_angle entries")
            return 1
        per_angle.append(r["per_angle"][0])
    per_angle.sort(key=lambda r: r["theta_deg"])

    # --- reference, independently re-derived (zero hand-copy) --------------
    ref = math.atan(mu_wall) * 180.0 / math.pi
    ref_check = abs(ref - ref_spec) < 5e-3

    # --- classification / got / rel_error / verdict (same as run.py) -------
    rest = [r["theta_deg"] for r in per_angle if r["state"] == "rest"]
    slide = [r["theta_deg"] for r in per_angle if r["state"] == "sliding"]
    bracketed = bool(rest and slide and max(rest) < ref < min(slide))
    if rest and slide:
        got = 0.5 * (max(rest) + min(slide))
    else:
        got = None
    rel_error = None if got is None else abs(got - ref) / abs(ref)
    # binding gate = rel_error <= rel_tol (task spec); strict bracketing
    # reported separately for transparency.
    verdict = "PASS" if (got is not None and rel_error is not None
                         and rel_error <= rel_tol) else "FAIL"

    wall_total = max(r.get("wall_s", 0.0) for r in per_angle)
    results = {
        "code": case["code"],
        "title": case["title"],
        "solver": case["solver"],
        "params": p,
        "material": case["material"],
        "ref": {
            "quantity": "critical_sliding_angle_deg",
            "value_spec": ref_spec,
            "value_rederived": ref,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
            "spec_matches_rederived": bool(ref_check),
        },
        "per_angle": per_angle,
        "classification": {
            "rest_angles_deg": rest,
            "sliding_angles_deg": slide,
            "largest_resting_deg": max(rest) if rest else None,
            "smallest_sliding_deg": min(slide) if slide else None,
            "brackets_ref_strict": bracketed,
        },
        "got": {"critical_sliding_angle_deg": got},
        "rel_error": {"critical_sliding_angle_deg": rel_error},
        "tolerance": case["tolerance"],
        "verdict": verdict,
        "provenance": {
            "round": args.round,
            "mission_id": args.mission_id,
            "job_id": args.job_id,
            "merge_script": os.path.abspath(__file__),
            "wall_s_total": round(wall_total, 2),
            "note": ("5 angles run in parallel on the cluster; per-angle "
                     "files merged here. got = midpoint of the measured "
                     "transition bracket [largest_resting, smallest_sliding]."),
        },
    }
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)

    verdict_doc = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "ref": {
            "quantity": "critical_sliding_angle_deg",
            "value_spec": ref_spec,
            "value_rederived": ref,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
            "spec_matches_rederived": bool(ref_check),
        },
        "got": {"critical_sliding_angle_deg": got},
        "rel_error": {"critical_sliding_angle_deg": rel_error},
        "tolerance": case["tolerance"],
        "repro_cmd": ("PYTHONPATH=src python benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py "
                      "--out artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json"),
        "artifacts": [
            "benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/case.json",
            "benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/run.py",
            "benchmarks/DEM-COULOMB-INCIPIENT-SLIDE/merge_r3.py",
            "artifacts/DEM-COULOMB-INCIPIENT-SLIDE/results.json",
            "artifacts/DEM-COULOMB-INCIPIENT-SLIDE/coulomb_cone.png",
        ],
        "notes": "",  # filled by caller
    }
    with open(os.path.abspath(args.verdict_out), "w") as fh:
        json.dump(verdict_doc, fh, indent=1)

    print(json.dumps({"verdict": verdict, "got": got, "ref": ref,
                      "rel_error": rel_error, "bracketed_strict": bracketed,
                      "out": out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
