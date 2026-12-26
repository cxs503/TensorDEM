#!/usr/bin/env python3
"""m35188 DEM-ROTATING-DRUM-REGIME: analyse the sweep, write results.json + verdict.json.

Reads the per-point JSON artifacts (point_*.json) and applies the PREDECLARED
transition rule frozen in case.json (execution.transition_measurement):

  got_ceasing_rolling      = smallest grid Fr with measured regime in {rolling, cascading}
  got_rolling_cataracting  = smallest grid Fr with measured regime in {cataracting, centrifuging}

PASS iff rel_error <= rel_tol (0.3) for BOTH quantities. No threshold is tuned
here: the classifier thresholds are the frozen MEASURED_REGIME_THRESHOLDS and the
tolerance is the spec's declared rel_tol.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def load_points(art_dir: str) -> tuple[list[dict], list[dict]]:
    main_pts, sens = [], []
    for path in sorted(glob.glob(os.path.join(art_dir, "point_*.json"))):
        with open(path) as f:
            d = json.load(f)
        if d.get("tag"):  # sensitivity jobs are not part of the main sweep
            obs = d.get("observables", {})
            sens.append({
                "tag": d["tag"], "fr": d["fr"], "dt_s": d["dt_s"], "seed": d["seed"],
                "regime_measured": d["regime_measured"],
                "wall_velocity_ratio": obs.get("wall_velocity_ratio"),
                "upper_flight_fraction": obs.get("upper_flight_fraction"),
                "r_p05_over_R": obs.get("r_p05_over_R"),
            })
        else:
            main_pts.append(d)
    main_pts.sort(key=lambda d: d["fr"])
    return main_pts, sens


def transitions(pts: list[dict]) -> dict:
    got_cr = got_rc = None
    for p in pts:
        reg = p["regime_measured"]
        if got_cr is None and reg in ("rolling", "cascading"):
            got_cr = p["fr"]
        if got_rc is None and reg in ("cataracting", "centrifuging"):
            got_rc = p["fr"]
    return {"regime_boundary_Fr_ceasing_rolling": got_cr,
            "regime_boundary_Fr_rolling_cataracting": got_rc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default=os.path.join(REPO, "artifacts", "DEM-ROTATING-DRUM-REGIME"))
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    case = json.load(open(os.path.join(HERE, "case.json")))
    pts, sens = load_points(args.art)
    if len(pts) != len(case["params"]["froude_numbers"]):
        raise SystemExit(f"expected {len(case['params']['froude_numbers'])} sweep points, got {len(pts)}")

    got = transitions(pts)
    refs = {r["quantity"]: r["value"] for r in case["ref"]}
    rel_tol = case["tolerance"]["rel_tol"]
    rel_error = {}
    for q, g in got.items():
        rel_error[q] = None if g is None else abs(g - refs[q]) / abs(refs[q])

    ok = all(v is not None and v <= rel_tol for v in rel_error.values())
    verdict = "PASS" if ok else "FAIL"

    results = {
        "case": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "points": [
            {
                "fr": p["fr"],
                "omega": p["omega"],
                "n_particles": p["n_particles"],
                "fill_realised": p["fill_realised"],
                "steps": p["steps"],
                "wall_time_s": p["wall_time_s"],
                "wall_velocity_ratio": p["observables"]["wall_velocity_ratio"],
                "upper_flight_fraction": p["observables"]["upper_flight_fraction"],
                "r_p05_over_R": p["observables"]["r_p05_over_R"],
                "airborne_fraction": p["observables"].get("airborne_fraction"),
                "regime_measured": p["regime_measured"],
                "regime_literature": p["regime_literature"],
                "closure_rel": p["ledger"].get("closure_rel"),
            }
            for p in pts
        ],
        "got": got,
        "ref": refs,
        "rel_error": rel_error,
        "rel_tol": rel_tol,
        "verdict": verdict,
    }
    if sens:
        results["sensitivity"] = sens
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {q: {"value": v, "unit": "dimensionless"} for q, v in refs.items()},
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": case["tolerance"]["quantity"],
                      "applied_to": "both quantities (spec declares rel_tol for rolling_cataracting only; same value applied to ceasing_rolling)"},
        "repro_cmd": "PYTHONPATH=src python benchmarks/DEM-ROTATING-DRUM-REGIME/run.py --out artifacts/DEM-ROTATING-DRUM-REGIME/results.json",
        "artifacts": [
            "artifacts/DEM-ROTATING-DRUM-REGIME/point_*.json",
            "benchmarks/DEM-ROTATING-DRUM-REGIME/results.json",
        ],
        "notes": "",
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=1)

    print(json.dumps({"verdict": verdict, "got": got, "rel_error": rel_error}, indent=1))


if __name__ == "__main__":
    main()
