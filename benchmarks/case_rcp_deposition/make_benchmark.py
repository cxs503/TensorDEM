#!/usr/bin/env python3
"""CASE-DEM-RCP-PACKING-FRACTION — benchmark artifact generator (L4 evidence).

Reads the production N=10000 deposition run artifacts (git-tracked JSON) and
emits ``runs/benchmark.json``: a programmatic ref-vs-got comparison with
per-gate error numbers.  Zero hand-copied numbers: every value is read from
the run artifacts or from the literature anchor constant below.

Reference anchors
-----------------
* phi_ref = 0.6366 — random close packing of monodisperse spheres,
  Bernal & Mason (1960) Nature 188:910 (DOI 10.1038/188910a0);
  Scott (1960) Nature 188:908.  (Same constant used by
  ``benchmarks/case_rcp_deposition/aggregate.py``.)
* Acceptance band: 0.62 <= phi <= 0.66 (feature ledger
  CASE-DEM-RCP-PACKING-FRACTION).

Usage
-----
::

    PYTHONPATH=src python benchmarks/case_rcp_deposition/make_benchmark.py
"""
from __future__ import annotations

import json
import os
import sys

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

# Literature anchor (Bernal & Mason 1960; Scott 1960) — see aggregate.py.
PHI_REF = 0.6366
BAND = (0.62, 0.66)

# Production runs (git-tracked artifacts under runs/).
RUNS_SPEC = {
    "frictionless": "deposition_n10000_mu0_kn4000_e0.1_seed1.json",
    "frictionless_seed2": "deposition_n10000_mu0_kn4000_e0.1_seed2.json",
    "frictionless_seed3": "deposition_n10000_mu0_kn4000_e0.1_seed3.json",
    "low_friction": "deposition_n10000_mu0.1_kn4000_e0.1_seed1.json",
}


def load(name: str) -> dict:
    with open(os.path.join(RUNS, name)) as fh:
        return json.load(fh)


def main() -> int:
    out = {
        "case": "CASE-DEM-RCP-PACKING-FRACTION",
        "metric": "steady-state bulk solid fraction of a gravity-deposited "
                  "packing of 10000 monodisperse spheres (d=1, periodic x-y, "
                  "frictional floor)",
        "ref": {
            "value": PHI_REF,
            "source": "Bernal & Mason (1960) Nature 188:910, DOI "
                      "10.1038/188910a0; Scott (1960) Nature 188:908",
            "band": list(BAND),
        },
        "runs": {},
        "gates": [],
    }

    for key, fname in RUNS_SPEC.items():
        d = load(fname)
        m = d["metrics"]
        phi = m["phi_bulk"]
        phi_corr = m["phi_bulk_overlap_corrected"]
        out["runs"][key] = {
            "artifact": f"benchmarks/case_rcp_deposition/runs/{fname}",
            "mu": d["spec"]["mu"],
            "kn": d["spec"]["kn"],
            "restitution": d["spec"]["restitution"],
            "seed": d["spec"]["seed"],
            "n_particles": d["spec"]["n_particles"],
            "dt_frac": d["spec"]["dt_frac"],
            "settled": d["settled"],
            "steps": d["steps"],
            "wall_clock_s": round(d["wall_clock"], 1),
            "got_phi_bulk": phi,
            "got_phi_overlap_corrected": phi_corr,
            "err_vs_ref_pct": round(100.0 * (phi / PHI_REF - 1.0), 4),
            "err_corr_vs_ref_pct": round(100.0 * (phi_corr / PHI_REF - 1.0), 4),
            "in_band": bool(BAND[0] <= phi <= BAND[1]),
            "coordination_bulk": m["coordination_bulk"],
            "max_overlap_over_d": m["max_pair_overlap_over_d"],
        }

    fr = out["runs"]["frictionless"]
    lf = out["runs"]["low_friction"]
    seeds = [out["runs"][k]["got_phi_bulk"]
             for k in ("frictionless", "frictionless_seed2", "frictionless_seed3")]

    def gate(gid, criterion, got, ok, extra=None):
        g = {"id": gid, "criterion": criterion, "got": got, "pass": bool(ok)}
        if extra:
            g.update(extra)
        out["gates"].append(g)

    gate("G1_frictionless_vs_ref",
         f"|phi/phi_ref - 1| < 3% (phi_ref={PHI_REF}, N=10000, mu=0, k_n=4000)",
         fr["got_phi_bulk"], abs(fr["err_vs_ref_pct"]) < 3.0,
         {"err_pct": fr["err_vs_ref_pct"]})
    gate("G2_low_friction_in_band",
         f"{BAND[0]} <= phi <= {BAND[1]} (mu=0.1, N=10000)",
         lf["got_phi_bulk"], lf["in_band"])
    gate("G3_frictionless_in_band",
         f"{BAND[0]} <= phi <= {BAND[1]} (mu=0, N=10000)",
         fr["got_phi_bulk"], fr["in_band"])
    gate("G4_overlap_correction_is_small",
         "|phi - phi_corr| / phi < 1% (mu=0)",
         abs(fr["got_phi_bulk"] - fr["got_phi_overlap_corrected"]) / fr["got_phi_bulk"],
         abs(fr["got_phi_bulk"] - fr["got_phi_overlap_corrected"]) / fr["got_phi_bulk"] < 0.01)
    gate("G5_seed_repeatability",
         "max spread of phi over 3 frictionless seeds < 0.005 (N=10000)",
         max(seeds) - min(seeds), max(seeds) - min(seeds) < 0.005,
         {"seeds": seeds})
    gate("G6_friction_loosens",
         "phi(mu=0.1) < phi(mu=0) (friction must not densify)",
         lf["got_phi_bulk"] - fr["got_phi_bulk"],
         lf["got_phi_bulk"] < fr["got_phi_bulk"])
    gate("G7_settled",
         "both production runs report settled=True",
         fr["settled"] and lf["settled"], fr["settled"] and lf["settled"])

    out["all_gates_pass"] = all(g["pass"] for g in out["gates"])
    out["repro_cmd"] = (
        "PYTHONPATH=src python benchmarks/case_rcp_deposition/run_case.py "
        "--n 10000 --mu 0.0 --seed 1 --out benchmarks/case_rcp_deposition/runs "
        "&& PYTHONPATH=src python benchmarks/case_rcp_deposition/run_case.py "
        "--n 10000 --mu 0.1 --seed 1 --out benchmarks/case_rcp_deposition/runs "
        "&& PYTHONPATH=src python benchmarks/case_rcp_deposition/make_benchmark.py"
    )
    out["impl_files"] = ["src/tensordem/deposition_packing.py"]
    out["entry"] = "benchmarks/case_rcp_deposition/run_case.py"
    out["run_artifacts"] = [
        f"benchmarks/case_rcp_deposition/runs/{f}" for f in RUNS_SPEC.values()
    ]
    out["integration_callers"] = [
        "src/tensordem/capabilities.py",
        "tests/test_rcp_deposition.py",
        "benchmarks/case_rcp_deposition/aggregate.py",
    ]
    out["tests"] = ["tests/test_rcp_deposition.py"]

    dest = os.path.join(RUNS, "benchmark.json")
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print(f"wrote {dest}: all_gates_pass={out['all_gates_pass']}")
    for g in out["gates"]:
        print(f"  {g['id']}: {'PASS' if g['pass'] else 'FAIL'} got={g['got']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
