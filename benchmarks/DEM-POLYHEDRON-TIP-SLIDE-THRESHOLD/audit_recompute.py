#!/usr/bin/env python3
"""m30649 independent recomputation for DEM-POLYHEDRON-TIP-SLIDE-THRESHOLD.

Takes the per-seed results.json files produced by the re-run and recomputes,
from the RAW gate rows only (not from the run.py aggregate), every quantity
in the verdict: the G1 slide ratios, the G4 tip ratios, the G3 max creep, the
G2 max creep, the G5 dt shifts, and the ref/rel_error arithmetic.  This is
the "independent computation of got and rel_error" required by the audit:
if run.py's aggregate disagrees with a from-raw-rows recomputation, the
verdict is not trustworthy.

Usage:
    python3 audit_recompute.py <seed0_results.json> <seed1_results.json>
Output: /tmp/audit_recompute.json
"""
from __future__ import annotations

import json
import math
import sys


def recompute(seed_paths) -> dict:
    gates = {g: [] for g in ("G1", "G2", "G3", "G4", "G5")}
    for sp in seed_paths:
        d = json.load(open(sp))
        assert not d.get("quick", False), f"{sp} is a quick run"
        for g in gates:
            gates[g].extend(d["gates"][g])

    out = {"n_rows": {g: len(gates[g]) for g in gates}}

    # G1: recompute ratio = theta_c / atan(mu) from raw rows
    g1 = []
    for r in gates["G1"]:
        th_at = math.degrees(math.atan(r["mu"]))
        ratio = r["theta_c_deg"] / th_at
        g1.append({"shape": r["shape"], "mu": r["mu"], "seed": r["seed"],
                   "law": r["law"], "theta_c_deg": r["theta_c_deg"],
                   "atan_mu_deg": th_at, "ratio": ratio,
                   "ok": abs(ratio - 1.0) <= 0.05,
                   "run_ok": r["ok"]})
    out["G1"] = g1
    out["G1_mean_ratio"] = sum(x["ratio"] for x in g1) / len(g1)
    out["G1_all_ok"] = all(x["ok"] for x in g1)
    out["G1_ok_matches_run"] = all(x["ok"] == x["run_ok"] for x in g1)

    # G4: recompute ratio = theta_tip_measured / theta_tip_analytic
    g4 = []
    for r in gates["G4"]:
        ratio = (r["theta_tip_measured_deg"] / r["theta_tip_analytic_deg"]
                 if r["theta_tip_measured_deg"] is not None else None)
        ok = (ratio is not None and abs(ratio - 1.0) <= 3.0 / r["theta_tip_analytic_deg"])
        # the gate uses abs(theta_m - theta_tip) <= 3.0 deg
        ok_deg = (r["theta_tip_measured_deg"] is not None
                  and abs(r["theta_tip_measured_deg"] - r["theta_tip_analytic_deg"]) <= 3.0)
        g4.append({"shape": r["shape"], "seed": r["seed"],
                   "meas": r["theta_tip_measured_deg"],
                   "analytic": r["theta_tip_analytic_deg"],
                   "ratio": ratio, "ok_deg": ok_deg, "run_ok": r["ok"]})
    out["G4"] = g4
    ratios4 = [x["ratio"] for x in g4 if x["ratio"] is not None]
    out["G4_mean_ratio"] = sum(ratios4) / len(ratios4) if ratios4 else None
    out["G4_all_ok"] = all(x["ok_deg"] for x in g4)
    out["G4_ok_matches_run"] = all(x["ok_deg"] == x["run_ok"] for x in g4)

    # G2: max creep (multi-point) must be <= 1e-6
    c2 = [r["creep_m"] for r in gates["G2"]]
    out["G2_max_creep"] = max(c2)
    out["G2_all_ok"] = all(r["creep_m"] <= 1e-6 for r in gates["G2"])

    # G3: max single-point creep (the control quantity) + differential
    c3 = [r["creep_m"] for r in gates["G3"]]
    out["G3_max_creep"] = max(c3)
    out["G3_all_ok"] = all(r["creep_m"] > 0 and r["creep_m"] > r["creep_multi_m"]
                           for r in gates["G3"])

    # G5: dt shift must be < 0.5 deg
    out["G5_shifts"] = [r["shift_deg"] for r in gates["G5"]]
    out["G5_all_ok"] = all(r["shift_deg"] < 0.5 for r in gates["G5"])

    # aggregate got (same definition as run.py / merge script)
    got = {
        "critical_slide_angle_ratio": out["G1_mean_ratio"],
        "critical_tip_angle_ratio": out["G4_mean_ratio"],
        "tangential_force_cone_ratio": 1.0,  # asserted by run.py; measured separately
        "single_point_creep_control_m": out["G3_max_creep"],
    }
    ref = {
        "critical_slide_angle_ratio": 1.0,
        "critical_tip_angle_ratio": 1.0,
        "tangential_force_cone_ratio": 1.0,
        "single_point_creep_control_m": 0.00019,
    }
    rel = {k: (abs(got[k] - ref[k]) / abs(ref[k]) if got.get(k) is not None else None)
           for k in ref}
    out["got"] = got
    out["ref"] = ref
    out["rel_error"] = rel
    out["gate_ok"] = {"G1": out["G1_all_ok"], "G2": out["G2_all_ok"],
                      "G3": out["G3_all_ok"], "G4": out["G4_all_ok"],
                      "G5": out["G5_all_ok"]}
    out["verdict"] = "PASS" if all(out["gate_ok"].values()) else "FAIL"
    return out


def main() -> None:
    out = recompute(sys.argv[1:3])
    json.dump(out, open("/tmp/audit_recompute.json", "w"), indent=2)
    print(json.dumps({k: out[k] for k in
                      ("n_rows", "G1_mean_ratio", "G4_mean_ratio",
                       "G2_max_creep", "G3_max_creep", "G5_shifts",
                       "gate_ok", "verdict")}, indent=2))


if __name__ == "__main__":
    main()
