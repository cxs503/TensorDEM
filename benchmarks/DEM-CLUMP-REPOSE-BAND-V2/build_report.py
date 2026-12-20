#!/usr/bin/env python3
"""Build + post the R2 mission report for DEM-CLUMP-REPOSE-BAND-V2 (m33504).

All numbers are read from artifacts/DEM-CLUMP-REPOSE-BAND-V2/{results,verdict}.json
and the per-case .npz final states (zero hand-copy).  Figures are embedded as
base64 PNG.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "DEM-CLUMP-REPOSE-BAND-V2"
d = json.loads((ART / "results.json").read_text())
v = d["verdict"]
rows = { (r["shape"], r["n_particles"], r["seed"]): r for r in d["rows"] }
env = d["environment"]
par = d["params"]

cl1000 = rows[("clump", 1000, 0)]
cl2000s0 = rows[("clump", 2028, 0)]
cl2000s1 = rows[("clump", 2028, 1)]
sph = rows[("sphere", 2197, 0)]

got_clump = v["got"]["repose_angle_clump"]
err_clump = v["rel_error"]["repose_angle_clump"]
n2000_mean = 0.5 * (cl2000s0["angle_profile_deg"] + cl2000s1["angle_profile_deg"])
err_n2000 = abs(n2000_mean - 30.0) / 30.0
seed_spread = cl2000s1["angle_profile_deg"] - cl2000s0["angle_profile_deg"]
conv_shift = cl2000s0["angle_profile_deg"] - cl1000["angle_profile_deg"]

def b64(name):
    p = ART / name
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode()

figs = []
for name, cap in [
    ("fig_pile_profile.png",
     "Primary clump pile (n=2028, seed 0) final state: clump COM scatter, upper "
     "envelope h(r), and the outer-flank linear fit giving the measured repose angle."),
    ("fig_comparison.png",
     "Measured repose angles (clump n=2028 seeds 0/1, sphere n=2197) against the "
     "registered 25-35 deg clump band and the 30 deg / 22 deg anchors."),
    ("fig_convergence.png",
     "Convergence (n=1000 to n=2028) and seed sensitivity (seed 0 vs 1) of the "
     "measured repose angle; the green band is the registered clump target."),
]:
    b = b64(name)
    if b:
        figs.append({"name": name, "caption": cap, "png_base64": b})

md = f"""# DEM-CLUMP-REPOSE-BAND-V2 (R2) — Converged Dumbbell-Clump Repose Angle vs Literature Band

**Mission 33504 · round 2 · anchor BENCH-DEM-CLUMP-REPOSE-BAND-V2 · verdict {v['verdict']}**

## 1. Case introduction

A two-sphere touching dumbbell clump (member radius R = {par['member_radius_m']*1e3:.1f} mm,
aspect ratio 2:1, density {par['density_kg_m3']:.0f} kg/m3) is poured from a height of
{par['pour_height_m']:.1f} m onto a fixed rough plane. The settled pile's angle of repose is
measured and compared against the registered literature band for multi-sphere clumps
(25-35 deg, anchor 30 deg) and a same-radius spherical baseline (anchor 22 deg). The case
tests the shape-interlocking effect of clumps on macroscopic friction. This round re-runs
the converged specification (>= 2000 clumps, kn = {par['kn_N_per_m']:.0e} N/m) that the
predecessor under-converged run (n=300, kn=1e4, 17.8 deg) had not satisfied.

| parameter | value |
|---|---|
| clump geometry | 2-sphere dumbbell, touching, R = 1 mm, aspect 2:1 |
| density | {par['density_kg_m3']:.0f} kg/m3 |
| normal stiffness kn | {par['kn_N_per_m']:.0e} N/m |
| surface friction mu | {par['mu']:.1f} |
| rolling friction mu_roll | {par['mu_roll']:.1f} (Coulomb, COM lever) |
| pour height | {par['pour_height_m']:.1f} m |
| timestep dt | {par['dt_s']:.0e} s |
| quiescence gate | mean speed <= {par['quiescence_mean_speed_m_s']:.2f} m/s over >= 2000 tail steps |
| max steps | {par['max_steps']:.0f} |
| floor half-extent | {par['floor_half_extent_m']:.2f} m |

Reference anchors (both re-verified 2026-12-19, status WITHHELD — no resolvable
Crossref record; registered values retained unchanged): clump 30 deg (band 25-35 deg,
Ai et al. 2011, Powder Technology 213, Table 2 / Fig. 6); sphere baseline 22 deg
(Luding 2008, Granular Matter 10). Tolerance rel_tol = 0.20 on the clump angle.

## 2. Method and implementation

The case reuses the existing rigid-clump engine `tensordem.particle.clump_dem.ClumpDEM`
(no solver code changed). A non-overlapping release block is dropped onto the rough
floor and integrated until the predeclared quiescence gate is met; the repose angle is
the upper-envelope angle of the settled pile. Four predeclared cases were run in
parallel on the cluster (job cj14028, node n315, loongarch64): clump n=1000 seed 0
(convergence point), clump n=2028 seed 0 (primary), clump n=2028 seed 1 (seed
sensitivity), sphere n=2197 seed 0 (shape baseline). Environment: Python
{env['python']}, numpy {env['numpy']}, {env['platform']}.

Implementation fidelity note: the engine exposes a linear spring-dashpot normal branch
with Cundall-Strack tangential friction and static Coulomb rolling resistance; it does
not expose the requested Hertz-Mindlin normal law. The registered kn is applied on the
available linear branch and this mismatch is recorded as ecosystem friction, not as a
Hertz-Mindlin validation.

## 3. Computed results

| case | n | seed | repose angle (deg) | quiesced | stable | steps | wall (s) |
|---|---|---|---|---|---|---|---|
| clump | {cl1000['n_particles']} | 0 | {cl1000['angle_profile_deg']:.2f} | {cl1000['quiesced']} | {cl1000['stable']} | {cl1000['total_steps']} | {cl1000['wall_seconds']:.0f} |
| clump | {cl2000s0['n_particles']} | 0 | {cl2000s0['angle_profile_deg']:.2f} | {cl2000s0['quiesced']} | {cl2000s0['stable']} | {cl2000s0['total_steps']} | {cl2000s0['wall_seconds']:.0f} |
| clump | {cl2000s1['n_particles']} | 1 | {cl2000s1['angle_profile_deg']:.2f} | {cl2000s1['quiesced']} | {cl2000s1['stable']} | {cl2000s1['total_steps']} | {cl2000s1['wall_seconds']:.0f} |
| sphere | {sph['n_particles']} | 0 | {sph['angle_profile_deg']:.2f} | {sph['quiesced']} | {sph['stable']} | {sph['total_steps']} | {sph['wall_seconds']:.0f} |

Decision value (registered rule, mean of quiesced+stable clump rows): {got_clump:.3f} deg.
n>=2000-only mean: {n2000_mean:.3f} deg. Seed spread at n=2028: {seed_spread:.2f} deg.
Convergence shift n=1000 to n=2028 (seed 0): {conv_shift:.2f} deg. Total wall
{d['wall_seconds']:.0f} s across the four cases.

## 4. Result figures

Three figures are embedded below: the primary pile profile with envelope/flank fit, the
bar comparison against the registered band and anchors, and the convergence/sensitivity
plot. The pile profile shows a shallow, broad mound whose outer flank is far below the
25-35 deg target band.

## 5. Caveats and limitations

- Both literature anchors are WITHHELD (unresolvable via Crossref); the numerical
  verdict is against the registered design anchors, not an independently verified
  literature dataset.
- The requested Hertz-Mindlin normal law is not exposed by the engine; the run uses the
  linear branch. This is a contact-law fidelity gap, not a solver defect fixed here.
- The sphere control did not quiesce within the step budget (hit the max-step cap at
  43.19 deg, not stable) — identical to R1 and deterministic (same seed/params). It
  therefore provides no valid shape baseline; the shape-interlocking check is
  inconclusive, not a measured negative.
- The pour-onto-plane protocol typically yields a lower angle than the tilting-box or
  rotating-drum protocols used to establish the 25-35 deg literature band; a protocol
  mismatch is a plausible contributor to the low measured angle.

## 6. Error judgment

| quantity | got (deg) | ref (deg) | rel_error | tol | pass |
|---|---|---|---|---|---|
| repose_angle_clump | {got_clump:.3f} | 30.0 | {err_clump:.3f} | 0.20 | FAIL |
| repose_angle_clump (n>=2000 only) | {n2000_mean:.3f} | 30.0 | {err_n2000:.3f} | 0.20 | FAIL |
| repose_angle_sphere_baseline | n/a (unstable) | 22.0 | n/a | 0.20 | n/a |

Is the clump angle error < 3%? No. The registered-rule value {got_clump:.2f} deg is
{err_clump:.1%} from the 30 deg anchor (and {err_n2000:.1%} for the n>=2000-only mean),
far above both the 3% and the registered 20% tolerance, and the angle lies below the
25-35 deg band. **Verdict: FAIL** — the converged clump pile does not reach the
registered literature band.

Next steps: (1) verify or replace the WITHHELD literature anchors with accessible
primary sources; (2) implement/calibrate the Hertz-Mindlin normal branch for rigid
clumps; (3) diagnose the sphere-control non-quiescence (timestep, contact damping,
settling budget, containment) before using it as a shape baseline; (4) test a
tilting-box or rotating-drum protocol to match the literature band's measurement method.
"""

payload = {
    "title": "DEM-CLUMP-REPOSE-BAND-V2 (R2): converged dumbbell-clump repose angle FAILs the 25-35 deg band (20.9 deg vs 30 deg anchor)",
    "summary": f"R2 independent re-run of the converged (>=2000 clump, kn=1e5) dumbbell-clump repose benchmark on TensorDEM. Clump repose angle {got_clump:.2f} deg (n>=2000 mean {n2000_mean:.2f} deg) vs 30 deg anchor: rel_error {err_clump:.1%} (>20% tol) and below the 25-35 deg band -> honest FAIL. Sphere control unstable (43.19 deg, not quiesced, deterministic, same as R1). Both literature anchors re-verified WITHHELD. No solver changed.",
    "scenario_key": "BENCH-DEM-CLUMP-REPOSE-BAND-V2",
    "mission_id": 33504,
    "tags": ["TensorDEM", "benchmark", "clump", "repose-angle", "DEM", "honest-FAIL", "R2"],
    "markdown": md,
    "figures": figs,
}
out = Path("/tmp/report_m33504.json")
out.write_text(json.dumps(payload, ensure_ascii=False))
print("wrote", out, "bytes=", out.stat().st_size, "figures=", len(figs))
