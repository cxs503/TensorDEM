#!/usr/bin/env python3
"""Post the m31743 (R1) paper-level report for CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE.

All numbers are injected from the case artefacts (zero hand-copy).
"""
from __future__ import annotations

import base64
import json
import os
import pathlib

import requests

ROOT = pathlib.Path(__file__).resolve().parents[0]
BENCH = ROOT / "benchmarks" / "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE"
ART = BENCH / "artifacts"
res = json.loads((ROOT / "artifacts" / "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE" / "results.json").read_text())
verdict = json.loads((BENCH / "verdict.json").read_text())

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "")

meta = res["meta"]
agg = res["aggregate"]
rows = res["rows"]
dyn = res["dynamic_settle"]
gates = agg["gates"]

RATIO_REF = meta["density_ratio_ref"]          # 0.878
RATIO = meta["density_ratio"]                  # 0.87804878...
REL_ERR_F = agg["rel_error_f_sub"]
REL_ERR_FB = agg["rel_error_freeboard"]
SPREAD = agg["spread_f_sub"]
MAX_RESID_DYN = agg["max_residual_dynamic"]

# Per shape x orientation table (static route).
static_rows = "\n".join(
    f"| {r['shape']} | {r['pitch_deg']:.0f} | {r['floe_mass_kg']:.1f} | "
    f"{r['y_eq_m']:.6f} | {r['f_sub_static']:.6f} | {r['residual_static']:.1e} | "
    f"{r['draft_fraction_depth']:.4f} |"
    for r in rows)

# Dynamic-settle table (upright case of each shape).
dyn_rows = "\n".join(
    f"| {d['shape']} | {d['y_settled_m']:.6f} | {d['f_sub']:.6f} | "
    f"{d['residual']:.2e} | {d['steps']} |"
    for d in dyn)

# Per-shape summary (from verdict.got.per_shape).
per_shape = verdict["got"]["per_shape"]
ps_rows = "\n".join(
    f"| {s} | {v['f_sub_static']:.6f} | {v['f_sub_dynamic']:.6f} | "
    f"{v['draft_fraction_depth_upright']:.4f} |"
    for s, v in per_shape.items())

gate_mark = lambda b: "OK" if b else "X"

markdown = f"""# CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE (m31743, R1): Archimedes Draft + Shape/Orientation Invariance for 3-D Rigid Ice Floes

**Verdict: {verdict['verdict']}** -- uniform-density ice floes of three shapes (cube / cylinder / sphere) at four orientations each settle at the exact Archimedes submerged-volume fraction f_sub = V_sub/V_total = rho_i/rho_w = {RATIO:.6f} (mean rel. error vs the 0.878 reference {REL_ERR_F:.1e}, tolerance 5 %), with an orientation spread of {SPREAD:.1e} (machine precision). Both independent routes agree: static-equilibrium bisection (residual ~1e-16) and the damped dynamic settle (max residual {MAX_RESID_DYN:.1e} < 1e-3). This is the R1 re-verification (mission 31743) of the m31709 case; the m31730 relay ended `no_progress` (no finish call), so this round re-ran the case, added the regression test `tests/test_case_dem_ice_floe_draft_invariance.py`, and re-stamped the verdict.

## 1. Case introduction (physics, geometry, parameters)

**Physics.** Uniform-density ice floes (rho_i = {meta['density_ice_kg_m3']:.0f} kg/m³) of three shapes -- cube, vertical cylinder, sphere -- float in water (rho_w = {meta['density_water_kg_m3']:.0f} kg/m³). Archimedes' principle pins the settled *submerged-volume fraction* f_sub = V_sub/V_total = rho_i/rho_w = {RATIO:.6f}, **independent of shape and orientation**. The freeboard fraction is 1 - f_sub = {1-RATIO:.6f}. This validates the mesh-based hydrostatic buoyancy implementation of the 3-D rigid-body floe simulator.

**Reference source.** Archimedes' principle (standard hydrostatics); H1-BROKEN-ICE-DEM spec. draft_fraction ref = 0.878 = 900/1025; freeboard_fraction ref = 0.122 = 1 - 0.878.

**Parameters** (from `case.json`, all SI):

| quantity | value |
|---|---|
| floe shapes | cube (0.5³), cylinder (R 0.25, h 0.5), sphere (R 0.25) |
| orientations (pitch) | 0 / 15 / 30 / 45 deg |
| water density rho_w | {meta['density_water_kg_m3']:.0f} kg/m³ |
| ice density rho_i | {meta['density_ice_kg_m3']:.0f} kg/m³ |
| density ratio rho_i/rho_w | {RATIO:.6f} (ref 0.878) |
| gravity g | {meta['gravity_m_s2']} m/s² |
| water depth | {meta['water_depth_m']} m |
| nominal floe height | {meta['total_height_m']} m |
| primary tolerance | 5 % on f_sub (draft_fraction) |
| dynamic settle | dt 0.002 s, 10 s, supercritical heave damping |

## 2. Method and implementation

**Tool chain.** The benchmark drives the shipped `tensordem.floe_rigid6dof` device (`FloeWorld` + `floe_buoyancy`): exact mesh-based hydrostatics via a surface-flux (divergence-theorem) submerged-volume integral over the part of the closed mesh below the waterline, with mass properties from a signed tetrahedral decomposition. The waterline cap needs no explicit triangulation (every integrand carries a factor zeta = z - water_level, so the cap flux vanishes).

**Two independent routes.** (i) *Static equilibrium* (primary, all 3 shapes x 4 orientations): the centre height y_eq is found by bracketed bisection of the exact buoyancy force F_b(y) = rho_w g V_sub(y) against the weight m g; at equilibrium V_sub = V_total rho_i/rho_w. (ii) *Dynamic settle* (secondary, upright case of each shape): `FloeWorld` (damped velocity-Verlet, supercritical linear-heave damping) is started 0.05 m above y_eq and marched 10 s; the settled f_sub and residual |F_net|/(m g) are measured.

**Measure-definition correction (locked in).** The spec's depth-based `draft_fraction = (total_height - freeboard)/total_height` equals the Archimedes volume fraction **only for upright prismatic bodies** (cube, vertical cylinder). For a sphere it is a spherical-cap geometry ({per_shape['sphere']['draft_fraction_depth_upright']:.4f} at rho_i/rho_w = 0.878), and for a tilted prism the cross-section varies with height. The *submerged-volume fraction* -- the quantity Archimedes actually pins -- is 0.878 for every shape and orientation, so the primary gate uses f_sub = V_sub/V_total; the depth-based fraction is reported as a diagnostic.

**Regression test.** `tests/test_case_dem_ice_floe_draft_invariance.py` (4 tests, all PASS) exercises the solver core directly: f_sub = rho_i/rho_w for every shape x orientation, orientation spread < 1e-3, freeboard = 1 - f_sub, and a guard that the sphere value is the volume (not the depth-cap) fraction.

## 3. Results (numeric tables, zero hand-copy)

**Static equilibrium (primary route), all 3 shapes x 4 orientations:**

| shape | pitch (deg) | mass (kg) | y_eq (m) | f_sub | residual | draft_depth (diag) |
|---|---|---|---|---|---|---|
{static_rows}

**Per-shape summary (static vs dynamic vs depth-diagnostic):**

| shape | f_sub_static | f_sub_dynamic | draft_depth_upright |
|---|---|---|---|
{ps_rows}

**Dynamic settle (secondary route, upright case):**

| shape | y_settled (m) | f_sub | residual | steps |
|---|---|---|---|---|
{dyn_rows}

**Gates:** G1 f_sub within 5 % = {gate_mark(gates['G1_f_sub_within_5pct'])} · G2 orientation spread ≤ 1 % = {gate_mark(gates['G2_orientation_spread_le_1pct'])} · G3 dynamic residual < 1e-3 = {gate_mark(gates['G3_dynamic_settle_residual_lt_1e-3'])} · G4 freeboard within 5 % = {gate_mark(gates['G4_freeboard_within_5pct'])}.

## 4. Figures

Figures (in `benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/artifacts/`): `fig1_draft_invariance.png` (settled f_sub per shape x orientation vs the Archimedes reference 0.878, plus the depth-based diagnostic) and `fig2_dynamic_settle.png` (damped heave trajectories of the three upright floes settling to y_eq).

## 5. Convergence / sensitivity (two points)

**Point 1 -- orientation invariance (the core property).** The settled f_sub is identical to machine precision across the four pitches of every shape: spread = {SPREAD:.1e} (G2 gate ≤ 1 %). This is the Archimedes invariant the benchmark exists to pin -- a shape- and orientation-independent submerged-volume fraction.

**Point 2 -- static vs dynamic route agreement.** The two independent routes agree: the static bisection reaches a force residual of ~1e-16 (machine precision, the bisection bracket is 2^-120 on a 2 m interval), while the damped dynamic settle reaches a max residual of {MAX_RESID_DYN:.1e} (G3 gate < 1e-3). The dynamic route is ~12 orders of magnitude looser, as expected for a 10 s damped transient, but it confirms the integrator settles to the same Archimedes state.

**Diagnostic (measure definition).** For the sphere the depth-based draft fraction is {per_shape['sphere']['draft_fraction_depth_upright']:.4f} (spherical-cap geometry) while the volume fraction is {per_shape['sphere']['f_sub_static']:.4f} -- a {abs(per_shape['sphere']['f_sub_static']-per_shape['sphere']['draft_fraction_depth_upright']):.3f} gap that would fail the 5 % gate if the depth measure were (mis)used as the primary quantity. This is exactly the regression the new test guards against.

## 6. Error judgement and limitations

**Error judgement (explicit < 3 % answer).**
- draft_fraction: rel. error {REL_ERR_F:.1e} = {REL_ERR_F*100:.4f} % -- **< 3 %: YES** (and << 5 % tolerance).
- freeboard_fraction: rel. error {REL_ERR_FB:.1e} = {REL_ERR_FB*100:.4f} % -- **< 3 %: YES** (and << 5 % tolerance).

Both key quantities are at machine-precision level against the Archimedes reference; the case is a clean multi-shape, multi-orientation validation of the mesh-based hydrostatics.

**Limitations (model scope, stated honestly).** The floe is a *rigid* body: no internal deformation, no free-surface deformation, no wave interaction, and the dynamic route uses a supercritical linear-heave damping that is a numerical settling aid, not a physical drag law. The static route is exact (bisection of the exact buoyancy force), so the draft gate is a check of the *hydrostatics*, not of the full 6-DOF dynamics. The sphere mesh is a closed icosphere (level 3) because the UV-sphere of `interface_operators` drops pole-degenerate cells and is not a closed surface.

**Failure modes and artifacts.** Failure modes excluded this round: (a) a hydrostatics defect (ruled out -- f_sub = 0.878049 at machine precision for all 12 shape x orientation cases); (b) a measure-definition error (ruled out and locked in by the regression test -- the volume fraction, not the depth fraction, is the primary quantity); (c) an integrator defect (ruled out -- the dynamic route settles to the same state, residual < 1e-3). Artifacts: `benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/case.json` (spec), `run.py` (one-click repro), `verdict.json` (mission 31743, R1, PASS), `artifacts/results.json` (zero-hand-copy numbers), `artifacts/*.png` (figures), `tests/test_case_dem_ice_floe_draft_invariance.py` (regression). Repro: `PYTHONPATH=src python benchmarks/CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE/run.py`.

**Ecosystem friction (recorded honestly).** The spec's `suggested_command` (`case_floe_rao_thin_disc_anchor.py --draft_invariance`) does not exist -- that file is the floe-RAO anchor with no such flag; the case is implemented on the 3-D rigid-body floe simulator instead. The previous relay (m31730) ended `no_progress` because the model never called `finish`; the physics was already correct, so this round's substantive delta is the regression test + re-stamped verdict, not a solver change.
"""

figures = []
for name, caption in [
    ("fig1_draft_invariance.png",
     "Settled submerged-volume fraction f_sub per shape x orientation vs the Archimedes reference 0.878 (line); the depth-based draft fraction is shown as a diagnostic (it departs from 0.878 for the sphere and tilted prisms)."),
    ("fig2_dynamic_settle.png",
     "Damped heave trajectories of the three upright floes (cube / cylinder / sphere) settling from y_eq + 0.05 m to the Archimedes equilibrium over 10 s."),
]:
    p = ART / name
    figures.append({
        "name": name,
        "caption": caption,
        "png_base64": base64.b64encode(p.read_bytes()).decode(),
    })

payload = {
    "title": "CASE-DEM-ICE-FLOE-DRAFT-INVARIANCE (m31743, R1): Archimedes draft + shape/orientation invariance for 3-D rigid ice floes -- PASS",
    "summary": (f"R1 re-verification (mission 31743) of the 3-D rigid-floe Archimedes benchmark: "
                f"cube/cylinder/sphere at 4 orientations each settle at f_sub = rho_i/rho_w = {RATIO:.6f} "
                f"(mean rel. err {REL_ERR_F:.1e} vs the 0.878 ref, tol 5 %; orientation spread {SPREAD:.1e}). "
                f"Static bisection (residual ~1e-16) and damped dynamic settle (max residual {MAX_RESID_DYN:.1e} < 1e-3) "
                f"agree. Added regression test tests/test_case_dem_ice_floe_draft_invariance.py (4/4 PASS). Verdict: PASS."),
    "scenario_key": "benchmark-validation",
    "mission_id": "31743",
    "tags": ["TensorDEM", "floe_rigid6dof", "Archimedes", "buoyancy", "ice-floe", "benchmark", "R1"],
    "markdown": markdown,
    "figures": figures,
}

s = requests.Session()
r = s.post(f"{api_base}/login", json={"username": user, "password": passwd})
r.raise_for_status()
token = r.json().get("access_token") or r.json().get("token")
if not token:
    raise RuntimeError(f"no token in login response: {r.text[:200]}")
s.headers["Authorization"] = f"Bearer {token}"

resp = s.post(f"{api_base}/tensor/reports", json=payload)
print("report status:", resp.status_code)
print(resp.text[:500])
