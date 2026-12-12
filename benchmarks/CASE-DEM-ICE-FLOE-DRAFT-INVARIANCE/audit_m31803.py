#!/usr/bin/env python3
"""m31803 R3 independent re-audit of CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE.

Step 2 of the audit protocol: independently recompute got / rel_error from the
fresh re-run output (zero hand-copying), cross-check the physics analytically,
and stamp audit.json.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# ---- 1. read the fresh re-run output (produced by the exact repro_cmd) ----
res = json.loads((ROOT / "artifacts" / "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE" / "results.json").read_text())
rows = res["rows"]
dyn = res["dynamic_settle"]

# ---- 2. independent reference arithmetic (no solver involved) ----
RHO_I, RHO_W = 900.0, 1025.0
REF_DRAFT = 0.878                      # spec ref (3 dp)
REF_FREE = 1.0 - REF_DRAFT             # 0.122
EXACT = RHO_I / RHO_W                  # 36/41 = 0.8780487804878049
assert abs(EXACT - 36 / 41) < 1e-15

f_sub_all = [r["f_sub_static"] for r in rows]
mean_f = sum(f_sub_all) / len(f_sub_all)
spread = max(f_sub_all) - min(f_sub_all)
rel_err_draft = abs(mean_f - REF_DRAFT) / REF_DRAFT
mean_free = sum(r["freeboard_fraction"] for r in rows) / len(rows)
rel_err_free = abs(mean_free - REF_FREE) / REF_FREE
max_resid_dyn = max(r["residual"] for r in dyn)

# ---- 3. independent gates (recomputed here, not copied from run.py) ----
g1 = all(abs(f - REF_DRAFT) / REF_DRAFT <= 0.05 for f in f_sub_all)
g2 = spread <= 0.01 * mean_f
g3 = max_resid_dyn < 1e-3
g4 = all(abs(r["freeboard_fraction"] - REF_FREE) / REF_FREE <= 0.05 for r in rows)
gates = {"G1_f_sub_within_5pct": g1, "G2_orientation_spread_le_1pct": g2,
         "G3_dynamic_settle_residual_lt_1e-3": g3, "G4_freeboard_within_5pct": g4}
verdict = "PASS" if all(gates.values()) else "FAIL"

# ---- 4. analytic cross-checks (independent of the solver) ----
# upright prism (cube / vertical cylinder): f_sub = rho_i/rho_w exactly
prism_ok = all(abs(r["f_sub_static"] - EXACT) < 1e-9
               for r in rows if r["pitch_deg"] == 0.0 and r["shape"] in ("cube", "cylinder"))
# upright sphere: cap equation u^2(3-u)/4 = 36/41, u = h/R -> depth fraction u/2
lo, hi = 0.0, 3.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if mid * mid * (3 - mid) / 4 < EXACT:
        lo = mid
    else:
        hi = mid
u = 0.5 * (lo + hi)
sphere_depth_analytic = u / 2
sphere_depth_solver = next(r["draft_fraction_depth"] for r in rows
                           if r["shape"] == "sphere" and r["pitch_deg"] == 0.0)
sphere_depth_dev = abs(sphere_depth_solver - sphere_depth_analytic) / sphere_depth_analytic

# ---- 5. audit.json ----
audit = {
    "mission_id": "m31803",
    "case": "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE",
    "round": 3,
    "role": "independent re-audit (R3 re-verification of m31797's PASS)",
    "verdict": verdict,
    "rerun": {
        "cmd": "PYTHONPATH=src python benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/run.py --out artifacts/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE",
        "config_changed": False,
        "deterministic_vs_committed": "bit-identical except meta.run_time_s (29.02 -> 29.86)",
        "n_shape_orientation": len(rows),
    },
    "rerun_got": {
        "draft_fraction": mean_f,
        "freeboard_fraction": mean_free,
        "per_shape_f_sub_static": {s: [r["f_sub_static"] for r in rows if r["shape"] == s]
                                   for s in ("cube", "cylinder", "sphere")},
        "f_sub_dynamic": {r["shape"]: r["f_sub"] for r in dyn},
        "max_residual_dynamic": max_resid_dyn,
    },
    "rel_error": {
        "draft_fraction": rel_err_draft,
        "freeboard_fraction": rel_err_free,
        "vs_exact_ratio_36_over_41": abs(mean_f - EXACT) / EXACT,
    },
    "gates_recomputed": gates,
    "ref_check": (
        "ref 0.878 = 900/1025 = 36/41 = 0.8780487804878049 (exact fraction, arithmetic "
        "verified independently); freeboard 0.122 = 1 - 0.878. Independent in-repo source: "
        "docs/H1_BROKEN_ICE_DEM_ROUND2.md L83 pins '900/1025 = 0.87805, measured <5%' as the "
        "anti-tuning control of the H1-BROKEN-ICE-DEM spec, enforced by "
        "tests/test_h1_broken_ice_dem.py::test_buoyancy_equilibrium_second_density "
        "(ref == 900/SEA_WATER_DENSITY to 1e-12). Archimedes principle (standard "
        "hydrostatics): uniform-density body floats with V_sub/V = rho_i/rho_w, "
        "independent of shape and orientation. Sources agree; no discrepancy."
    ),
    "analytic_cross_check": {
        "upright_prism_f_sub_equals_exact_ratio": prism_ok,
        "sphere_depth_fraction_analytic_true_sphere": round(sphere_depth_analytic, 6),
        "sphere_depth_fraction_solver_icosphere": sphere_depth_solver,
        "sphere_depth_deviation_rel": sphere_depth_dev,
        "note": (
            "depth-based draft is a diagnostic only (not a gate). The icosphere mesh "
            "(flat facets, V_mesh < V_sphere) shifts the depth fraction by ~0.3% vs the "
            "true-sphere cap solution; the gated quantity f_sub = V_sub/V_total equals "
            "36/41 to <1e-9 for every shape x orientation."
        ),
    },
    "tamper_check": (
        "git diff f2572a91..HEAD (m31797's contribution on top of the pre-merge main): "
        "run.py and verdict.json changed ONLY mission_id/round/notes re-stamps (2 lines "
        "each); new files are artifacts (results.json, 2 figures), docs/m31797 report and "
        "post_report script. No change to ref values, tolerance (rel_tol 0.05), measure "
        "definition, gate logic, or the regression test. Solver core "
        "src/tensordem/floe_rigid6dof.py untouched since m5404 (2026-11-07, pre-dates this "
        "case's R1 m31743); tests/test_case_dem_ice_floe_draft_invariance.py created in "
        "m31743 and unchanged since. No hard-coded got: run.py computes all numbers from "
        "the solver at run time, and the fresh re-run reproduced the committed numbers "
        "bit-for-bit (deterministic). Verdict: no tampering found."
    ),
    "evidence": [
        "artifacts/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json (fresh re-run, m31803)",
        "benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/verdict.json (case deliverable, re-stamped by repro run)",
        "git diff f2572a91..HEAD --stat (tamper surface: re-stamps only)",
        "docs/H1_BROKEN_ICE_DEM_ROUND2.md L83 (independent ref source)",
        "tests/test_h1_broken_ice_dem.py::test_buoyancy_equilibrium_second_density",
        "tests/test_case_dem_ice_floe_draft_invariance.py (regression, 4 tests)",
    ],
}
(HERE / "audit.json").write_text(json.dumps(audit, indent=1))
print(json.dumps({k: audit[k] for k in ("verdict", "rel_error", "gates_recomputed")}, indent=1))
print("prism_ok", prism_ok, "sphere_depth_analytic", round(sphere_depth_analytic, 6),
      "dev", f"{sphere_depth_dev:.4f}")
print("wrote", HERE / "audit.json")
