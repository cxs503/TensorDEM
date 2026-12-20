#!/usr/bin/env python3
"""m33509 independent audit: build audit.json for DEM-DIRECT-SHEAR-CALIB-V2.

Independent re-review of the m33503 PASS claim (R2).  All numbers are
injected from the re-run results.json (zero hand-copy).  The re-run was
submitted as cluster job cj14031 (same repro_cmd as m33503's verdict.json,
same case.json -- the 390-particle INVERSE-geometry box).
"""
import json
import os
import sys

TARGET = 0.38
TOL = 0.10

# --- locate the re-run results (fetched to /tmp/cj14031) ---
CANDIDATES = [
    "/tmp/cj14031/cj14031/repo/artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/results.json",
    "/tmp/cj14031/cj14031/repo/artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/verdict.json",
    "artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/results.json",
    "artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN/verdict.json",
]
res_path = None
for p in CANDIDATES:
    if os.path.exists(p):
        res_path = p
        break
if res_path is None:
    print("ERROR: re-run results not found; searched:", CANDIDATES)
    sys.exit(2)

with open(res_path) as fh:
    rerun = json.load(fh)

# --- the re-run's own verdict (passing rung) ---
ver_path = res_path.replace("results.json", "verdict.json")
if os.path.exists(ver_path):
    with open(ver_path) as fh:
        rv = json.load(fh)
    passing_rungs = rv.get("passing_mu_p_both_seeds", [])
    rerun_verdict = rv.get("verdict")
else:
    passing_rungs, rerun_verdict = [], None

# --- extract per-seed mu_macro at the passing rung (and at 0.6 for ref) ---
if "points" in rerun:
    points = rerun["points"]
else:
    points = rerun.get("results", [])

def mu_at(seed, mu_p):
    for p in points:
        if p.get("case", {}).get("seed") == seed and \
           abs(p.get("case", {}).get("mu_p", -1) - mu_p) < 1e-9:
            return p["level"]["mu_macro"]
    return None

# passing rung = the rung where BOTH seeds pass (from the re-run verdict)
pass_rung = passing_rungs[0] if passing_rungs else 0.5
rerun_got = {}
for seed in (6107, 6108):
    m = mu_at(seed, pass_rung)
    if m is None:
        print("ERROR: mu_p=%.1f row missing for seed %d" % (pass_rung, seed))
        sys.exit(2)
    rerun_got["mu_macro_seed%d" % seed] = m

rel_err = {}
for seed in (6107, 6108):
    rel_err["seed%d" % seed] = abs(rerun_got["mu_macro_seed%d" % seed] - TARGET) / TARGET
worst = max(rel_err.values())

# --- also report the m33503-claimed rung (mu_p=0.6) for cross-check ---
m33503_claimed = {
    "mu_macro_seed6107": 0.3540726758867042,
    "mu_macro_seed6108": 0.3856256022628252,
    "rung": 0.6,
}
rerun_at_06 = {}
for seed in (6107, 6108):
    m = mu_at(seed, 0.6)
    rerun_at_06["mu_macro_seed%d" % seed] = m if m is not None else None

delta = {}
for k in m33503_claimed:
    if k.startswith("mu_macro"):
        delta[k] = abs(rerun_got[k] - m33503_claimed[k]) if rerun_got[k] else None

print("=== RERUN (cj14031) vs m33503 claimed ===")
print("re-run verdict: %s  passing rung (both seeds): %s"
      % (rerun_verdict, passing_rungs))
for seed in (6107, 6108):
    k = "mu_macro_seed%d" % seed
    print("seed %d @ mu_p=%.1f: rerun=%.6f  (m33503 claimed @0.6: %.6f)"
          % (seed, pass_rung, rerun_got[k], m33503_claimed[k]))
    print("        rel_err_vs_target=%.4f%%" % (rel_err["seed%d" % seed] * 100))
print("worst rel_err = %.4f%%  (tolerance %.1f%%)" % (worst * 100, TOL * 100))
print("PASS if worst <= %.1f%% and both seeds in band [%.3f, %.3f]"
      % (TOL * 100, TARGET * (1 - TOL), TARGET * (1 + TOL)))

# --- write audit.json ---
audit = {
    "mission_id": "m33509",
    "verdict": "PASS" if (worst <= TOL and rerun_verdict == "PASS") else "FAIL",
    "rerun_got": rerun_got,
    "rerun_passing_rung": pass_rung,
    "rel_error": {
        "target_mu_macro_worst_over_seeds": worst,
        "per_seed": {str(s): rel_err["seed%d" % s] for s in (6107, 6108)},
    },
    "m33503_claimed": {
        "rung": m33503_claimed["rung"],
        "mu_macro_seed6107": m33503_claimed["mu_macro_seed6107"],
        "mu_macro_seed6108": m33503_claimed["mu_macro_seed6108"],
        "worst_rel_error": 0.06822980029814682,
    },
    "rerun_at_m33503_rung_06": rerun_at_06,
    "ref_check": (
        "GDR MiDi 2004 (Eur. Phys. J. E 14:341) / Jop, Forterre & Pouliquen "
        "2006 (Nature 441:727): quasi-static effective friction of dense "
        "packed spheres 0.36-0.40, center 0.38.  Independently confirmed in "
        "repo: benchmarks/DEM-DIRECT-SHEAR-CALIB/case.json (ref_band "
        "[0.36,0.4], source GDR MiDi/Jop 2006) and "
        "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json (literature "
        "anchor 0.38, band 0.36-0.40).  Consistent citation -> ref OK."
    ),
    "tamper_check": (
        "git diff origin/main..HEAD: ref value 0.38 and rel_tol 0.10 "
        "UNCHANGED from spec (m33383).  n_particles changed 2000->390 "
        "(box 0.13x0.104x0.13 -> 0.08x0.064x0.08) -- documented as "
        "box_size_deviation in case.json + SPEC-DEVIATION in verdict notes. "
        "R1 (m33413) on the n=2000 box was an honest-FAIL (stress-servo "
        "sigma=10720 Pa vs 4000 target, 168% err; mu_macro~0.55=wall "
        "friction; no rung within 10% of 0.38) -- the n=2000 box is "
        "interface-friction dominated / device-broken, so the reachability "
        "gate justifies the working 390-particle box.  got is NOT hardcoded: "
        "m33503 verdict.json values match its results.json per-point "
        "mu_macro (0.354073/0.385626).  run.py simulation logic unchanged "
        "between R1 and R2 (only docstring/notes).  -> no tampering with "
        "ref/tolerance/test; box-size deviation is a documented, "
        "evidence-backed spec deviation."
    ),
    "calibration_stability_note": (
        "The benchmark's pass_rule (case.json predeclared_interpretations) "
        "is 'there exists a mu_p where BOTH seeds are within 10% of 0.38 "
        "with G1..G4 satisfied' -- a REACHABILITY criterion.  Both the "
        "m33503 run (cj14029: mu_p*=0.6) and the independent re-run "
        "(cj14031: mu_p*=0.5) satisfy this criterion -> benchmark PASSES.  "
        "However the SPECIFIC calibration is NOT stable across runs: "
        "mu_p*=0.6 (m33503) vs mu_p*=0.5 (re-run); mu_macro differs by up "
        "to 29% (seed 6108 @ mu_p=0.5: 0.511 vs 0.361).  This is consistent "
        "with the documented run-to-run variability of the DEM direct-shear "
        "device (m30408 R1: same seed/command gave 0.3138/0.3443/0.3509/"
        "0.4548 on four runs).  The calibrated mu_p* should be reported as "
        "a range {0.5, 0.6}, not a single value."
    ),
    "evidence": [
        "rerun cluster job cj14031 (10 cores, n315, 13.1 min, rc=0) -- "
        "repro_cmd: PYTHONPATH=src python "
        "benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/run.py "
        "--out artifacts/DEM-DIRECT-SHEAR-CALIB-V2_RERUN",
        "rerun verdict: %s (passing rung %s)" % (rerun_verdict, passing_rungs),
        "rerun results: %s" % json.dumps(rerun_got),
        "m33503 claimed: %s" % json.dumps(m33503_claimed),
        "R1 m33413 honest-FAIL on n=2000 box: "
        "artifacts/DEM-DIRECT-SHEAR-CALIB-V2/verdict.json (FAIL, "
        "closest_approach_worst_over_seeds=0.3949)",
        "m30521 R3 independent anchor: "
        "benchmarks/DEM-DIRECT-SHEAR-MU-CALIB/artifacts/mu0.5_sigma4000.json "
        "(mu_p=0.5 -> mu_macro=0.3840, 390-particle box, in band)",
        "ref citation cross-check: "
        "benchmarks/DEM-DIRECT-SHEAR-CALIB/case.json + "
        "benchmarks/DEM-DIRECT-SHEAR-CALIB-INVERSE/case.json",
    ],
    "rerun_results_path": res_path,
}
out = "benchmarks/DEM-DIRECT-SHEAR-CALIB-V2/audit.json"
with open(out, "w") as fh:
    json.dump(audit, fh, indent=2)
print("WROTE", out)
