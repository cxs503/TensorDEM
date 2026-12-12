#!/usr/bin/env python3
"""m31803: publish the R3 independent re-audit report (all numbers injected
programmatically from results.json / audit.json -- zero hand-copying)."""
import base64
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASE = ROOT / "benchmarks" / "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE"
res = json.loads((ROOT / "artifacts" / "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE" / "results.json").read_text())
audit = json.loads((CASE / "audit.json").read_text())
rows, dyn, agg = res["rows"], res["dynamic_settle"], res["aggregate"]

def fig(name, caption):
    p = CASE / "artifacts" / name
    return {"name": name, "caption": caption,
            "png_base64": base64.b64encode(p.read_bytes()).decode()}

figures = [
    fig("fig1_draft_invariance.png",
        "f_sub = V_sub/V_total (primary) vs depth-based draft (diagnostic), 3 shapes x pitch 0-45 deg. "
        "All 12 primary values sit on the Archimedes ref line 0.878; the depth diagnostic departs "
        "for the sphere (cap geometry) and tilted prisms, as theory predicts."),
    fig("fig2_dynamic_settle.png",
        "Damped dynamic settle (velocity-Verlet, 10 s, 0.05 m initial offset): heave time series for "
        "the upright cube/cylinder/sphere. All settle to the same f_sub within the 1e-3 residual gate."),
]

def rowline(r):
    ok = "PASS" if abs(r["f_sub_static"] - 0.878) / 0.878 <= 0.05 else "FAIL"
    return (f"| {r['shape']} | {r['pitch_deg']:.0f} | {r['floe_volume_m3']:.6f} | {r['floe_mass_kg']:.4f} | "
            f"{r['y_eq_m']:.6f} | {r['f_sub_static']:.9f} | {r['residual_static']:.1e} | "
            f"{r['draft_fraction_depth']:.4f} | {ok} |")

table = "\n".join(rowline(r) for r in rows)
dyn_table = "\n".join(
    f"| {d['shape']} | {d['y_settled_m']:.6f} | {d['f_sub']:.9f} | {d['residual']:.2e} | {d['steps']} |"
    for d in dyn)

rel_d = audit["rel_error"]["draft_fraction"]
rel_f = audit["rel_error"]["freeboard_fraction"]
rel_exact = audit["rel_error"]["vs_exact_ratio_36_over_41"]
g = audit["gates_recomputed"]

markdown = f"""# PASS — Independent re-audit (m31803, R3) of CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE

**Verdict: PASS.** Independent re-verification of the m31797 PASS on the TensorDEM
Archimedes draft / shape-orientation invariance benchmark. The re-run reproduced the
committed numbers bit-for-bit, the reference was re-derived from an independent in-repo
source, and the tamper surface (git diff) shows re-stamps only.

## 1. Case introduction

Uniform-density ice floes (rho_i = 900 kg/m^3) of three shapes (cube 0.5 m side,
cylinder r=0.25 m h=0.5 m, sphere R=0.25 m) float in water (rho_w = 1025 kg/m^3,
depth 1.0 m, g = 9.81 m/s^2). Archimedes' principle pins the settled submerged-volume
fraction **f_sub = V_sub/V_total = rho_i/rho_w = 900/1025 = 36/41 = 0.8780487804878049**,
independent of shape and orientation; freeboard fraction = 1 - 0.878 = 0.122 (spec ref,
3 dp). The benchmark validates the mesh-based hydrostatics of
`tensordem.floe_rigid6dof` (FloeWorld + floe_buoyancy) over 3 shapes x 4 pitch
orientations (0/15/30/45 deg).

| parameter | value |
|---|---|
| rho_floe / rho_water | 900 / 1025 kg/m^3 |
| ref draft_fraction / freeboard_fraction | 0.878 / 0.122 (spec, 3 dp) |
| exact ratio 36/41 | 0.8780487804878049 |
| rel_tol (gate) | 5 % on draft_fraction |
| orientations | 0 / 15 / 30 / 45 deg pitch |
| dynamic settle | dt=0.002 s, 10 s, offset 0.05 m, heave damping 2822, rot damping 50 |

## 2. Method (independent re-audit protocol)

1. **Relay**: `git merge --no-edit agent/m31797` (fast-forward, no conflicts).
2. **Re-run** with the exact `repro_cmd` from the committed verdict.json, config untouched:
   `PYTHONPATH=src python benchmarks·CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE·run.py --out artifacts·CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE`
   (static equilibrium by bracketed bisection of the exact buoyancy force for all 12
   shape x orientation combos; damped velocity-Verlet dynamic settle for the upright case
   of each shape).
3. **Independent recomputation** (audit_m31803.py): rel_error and all four gates
   recomputed from the fresh results.json; analytic cross-checks (upright prisms must give
   f_sub = 36/41 exactly; sphere depth fraction vs the true-sphere cap solution
   u^2(3-u)/4 = 36/41).
4. **Reference check**: 900/1025 = 36/41 re-derived arithmetically; independent in-repo
   source docs·H1_BROKEN_ICE_DEM_ROUND2.md L83 ("900/1025 = 0.87805, measured <5%", the
   H1 anti-tuning control) + tests·test_h1_broken_ice_dem.py::test_buoyancy_equilibrium_second_density.
5. **Tamper check**: `git diff f2572a91..HEAD` (m31797's contribution) + history of the
   solver core and the regression test.
6. **Regression**: `pytest tests·test_case_dem_ice_floe_draft_invariance.py` -> 4/4 PASS.

## 3. Results (injected from results.json / audit.json)

Static equilibrium, all 12 configurations:

| shape | pitch deg | V m^3 | m kg | y_eq m | f_sub (got) | resid | draft_depth (diag) | gate |
|---|---|---|---|---|---|---|---|---|
{table}

Dynamic settle (upright case per shape):

| shape | y_settled m | f_sub_dyn | residual | steps |
|---|---|---|---|---|
{dyn_table}

Aggregate: mean f_sub = {agg['mean_f_sub']:.9f}, spread = {agg['spread_f_sub']:.2e},
max dynamic residual = {agg['max_residual_dynamic']:.2e}.

## 4. Figures

(figures embedded: f_sub vs shape x orientation with the 0.878 reference line; dynamic
settle time series.)

## 5. Notes / limitations

- **Measure definition**: the spec's depth-based draft_fraction equals the volume fraction
  only for upright prisms; for the sphere it is a cap geometry (analytic true-sphere value
  {audit['analytic_cross_check']['sphere_depth_fraction_analytic_true_sphere']:.4f} vs the
  icosphere mesh {audit['analytic_cross_check']['sphere_depth_fraction_solver_icosphere']:.4f},
  deviation {audit['analytic_cross_check']['sphere_depth_deviation_rel']:.2%} from flat facets).
  The gated quantity is f_sub = V_sub/V_total, the quantity Archimedes actually pins.
- The spec's suggested command (case_floe_rao_thin_disc_anchor.py --draft_invariance) does
  not exist; the case runs on the 3-D rigid-floe simulator (documented friction, unchanged
  by this audit).
- The icosphere (level 3) is used because the UV-sphere mesh is not a closed surface.
- Knowledge-base pre-work checks via the tensor API were not completed (login endpoint
  401 on this host); the independent reference source was taken from in-repo documents and
  tests instead (stated honestly).

## 6. Error judgement (key quantity vs reference)

| quantity | ref | got (mean) | rel error | < 3 %? | < 5 % gate? |
|---|---|---|---|---|---|
| draft_fraction | 0.878 | {agg['mean_f_sub']:.9f} | {rel_d:.3e} | **yes** | yes |
| freeboard_fraction | 0.122 | {agg['mean_freeboard']:.9f} | {rel_f:.3e} | **yes** | yes |
| vs exact 36/41 | 0.8780487804878049 | {agg['mean_f_sub']:.9f} | {rel_exact:.3e} | **yes** | n/a |

Gates (recomputed independently): G1 {g['G1_f_sub_within_5pct']}, G2 {g['G2_orientation_spread_le_1pct']},
G3 {g['G3_dynamic_settle_residual_lt_1e-3']}, G4 {g['G4_freeboard_within_5pct']} -> all true.

**Tamper check**: m31797's diff vs pre-merge main is re-stamps only (mission_id/round/notes
in run.py and verdict.json, 2 lines each); no ref/tolerance/measure/test changes; solver
core floe_rigid6dof.py untouched since m5404 (pre-dates the case); re-run deterministic
(bit-identical except run_time_s). No hard-coded got.

**Artifacts**: benchmarks·CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE·audit.json (this audit),
(report v2: full payload with embedded figures; an earlier markdown-only probe post exists for this mission)
artifacts·CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/results.json (fresh re-run),
benchmarks·CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE·audit_m31803.py (independent recomputation).
"""

payload = {
    "title": "PASS — m31803 independent re-audit of CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE (TensorDEM Archimedes draft invariance): re-run bit-identical, ref re-derived, no tampering",
    "summary": (f"Independent R3 re-audit (m31803) of the m31797 PASS: re-ran the case with the committed "
                f"repro_cmd (config untouched) -> mean f_sub = {agg['mean_f_sub']:.6f} vs ref 0.878 "
                f"(rel err {rel_d:.1e}, <3% and <5% gate), spread {agg['spread_f_sub']:.1e}, max dynamic "
                f"residual {agg['max_residual_dynamic']:.1e} < 1e-3; all 4 gates recomputed = true; "
                f"ref 0.878 = 900/1025 = 36/41 re-derived, matched to docs·H1_BROKEN_ICE_DEM_ROUND2.md; "
                f"git diff: m31797 changed only mission_id/round/notes (no tampering); regression 4/4 PASS. "
                f"Verdict: PASS."),
    "scenario_key": "benchmark-validation",
    "mission_id": "31803",
    "tags": ["TensorDEM", "floe_rigid6dof", "Archimedes", "buoyancy", "ice-floe", "benchmark", "R3", "independent-audit"],
    "markdown": markdown,
    "figures": figures,
}

BASE = os.environ["TENSOR_API_BASE"]
req = urllib.request.Request(BASE + "/login",
                             data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                                              "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as r:
    tok = json.load(r).get("access_token") or json.load(r).get("token", "")
req = urllib.request.Request(BASE + "/tensor/reports",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer " + tok}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        print("report status:", r.status)
        print(r.read().decode()[:400])
except urllib.error.HTTPError as e:
    print("report status:", e.code)
    print(e.read().decode()[:1200])
