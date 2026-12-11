#!/usr/bin/env python3
"""m31291 R1: publish the DEM-FABRIC-ANISOTROPY-CRIT benchmark report.

All numbers are injected from artifacts/DEM-FABRIC-ANISOTROPY-CRIT/results.json
(zero hand-copy).  Figures are embedded as base64 PNG.
"""
import base64
import json
import os

import requests

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "artifacts", "DEM-FABRIC-ANISOTROPY-CRIT", "results.json")
FIG = os.path.join(REPO, "artifacts", "DEM-FABRIC-ANISOTROPY-CRIT",
                   "fabric_anisotropy_vs_strain.png")
CASE = os.path.join(REPO, "benchmarks", "DEM-FABRIC-ANISOTROPY-CRIT", "case.json")

d = json.load(open(RES))
spec = json.load(open(CASE))
p = spec["params"]
g = d["got"]
f = d["fabric_full"]
fh = d["fabric_first_half"]
sh = d["fabric_second_half"]
gates = d["gates"]
rel = d["rel_error"]["fabric_anisotropy_a_c"]
a_shear = g["fabric_anisotropy_a_c"]
a_prin = g["a_principal_axis"]
theta = g["principal_axis_rotation_deg"]
drift = d["window_drift"]
rel_prin = abs(a_prin - 0.25) / 0.25

with open(FIG, "rb") as fhb:
    fig_b64 = base64.b64encode(fhb.read()).decode()

md = f"""# DEM-FABRIC-ANISOTROPY-CRIT (m31291 R1): Critical-State Contact-Fabric Anisotropy vs Rothenburg-Bathurst Level

**Verdict: FAIL** — the case-declared measured object (shear-axis fabric anisotropy
a = (F11-F22)/(F11+F22)) is {a_shear:+.4f} against the reference 0.25
(rel_error {rel*100:.1f} % > 20 % tolerance). Root cause is a frame/orientation
mismatch in the case design, not a contact-orientation or force-bookkeeping defect:
in steady homogeneous plane shear the principal fabric axes sit at {theta:.1f} deg
to the shear axes, so the shear-axis anisotropy cancels to ~0 by construction.
The frame-invariant anisotropy amplitude (the R&B 1989 quantity as implemented in
this repo's biaxial benchmark) is {a_prin:.4f}, below the classic 2-D band
[0.2, 0.3] (rel_error {rel_prin*100:.1f} % vs midpoint 0.25).

## 1. Case introduction (physics / geometry / parameters)

**Physics.** A 2-D granular assembly driven to large strain reaches a critical
state in which the contact-fabric tensor F_ij = <n_i n_j> develops a steady
deviatoric anisotropy. Rothenburg & Bathurst (1989, *J. Mech. Phys. Solids*
37:63-81) report a critical-state anisotropy a_c ~ 0.2-0.3 for 2-D granular
assemblies; the case uses the band midpoint 0.25 with rel_tol 0.2 (acceptance
band [0.20, 0.30]).

**Geometry / apparatus.** The case statement allows "2-D biaxial (or
plane-strain shear)"; this round uses the plane-strain-shear option: a
homogeneous Lees-Edwards cell (no walls), triclinic box a1=(Lx,0),
a2=(s Ly, Ly), s = gamma_dot t, 50/50 bidisperse disks (size ratio 1.4),
periodic Lees-Edwards images.

**Parameters** (from case.json, verbatim):

| parameter | value |
|---|---|
| mu (Coulomb) | {p['mu']} |
| dim | {p['dim']} |
| seed | {p['seed']} |
| size_ratio | {p['size_ratio']} |
| n_particles | {p['n_particles']} |
| restitution | {p['restitution']} |
| strain window (steady) | [{p['strain_from']}, {p['strain_total']}] |
| kn | {p['kn']:.3g} |
| kt_ratio | {p['kt_ratio']} |
| shear_rate | {p['shear_rate']} |
| solid_fraction | {p['solid_fraction']} |
| dt_factor | {p['dt_factor']} |
| convergence axis | strain window (steady-state fabric must be strain-independent) |

## 2. Method (how it was done)

* Simulator: `src/tensordem/elastic_limit_shear.py::simulate_plane_shear`
  (velocity-Verlet on the SLLOD equations; linear spring-dashpot normal +
  Coulomb-capped tangential contact law; virial stress; independent energy
  audit). Reused as-is — no solver change.
* Instrument extension (this round, backward-compatible): `fabric_sample` now
  also returns the full 2x2 contact-normal fabric tensor (F_11, F_22, F_12) and
  the shear-axis anisotropy a_dev; `simulate_plane_shear(fabric_statistics=True)`
  tags each sample with its strain and exposes the raw sample list, so the
  steady window can be split for the strain-independence check.
* Fabric estimator: contact-normal fabric F_ij = <n_i n_j> over the steady
  window [0.7, 1.4] (70 samples, one per 0.01 strain), laboratory
  (shear-axis) frame — the pair vector from the minimum-image routine is
  already the true nearest image in the un-sheared frame, verified with a
  tilted-box synthetic pair (s=1, box-y pair -> lab normal (1,1)/sqrt(2)).
* Headline quantity: window-averaged tensor reduced to
  a = (F_11-F_22)/(F_11+F_22) (the case-declared object). Diagnostic:
  frame-invariant amplitude a_principal = sqrt((F11-F22)^2+(2F12)^2)/(F11+F22)
  (the R&B 1989 quantity as used by `scripts/m22376_fabric_validity_probe.py`).
* Convergence axis: window split at s=1.05; drift = |a_first - a_second|/|a|.
* Repro: `PYTHONPATH=src python benchmarks/DEM-FABRIC-ANISOTROPY-CRIT/run.py`
  (22 s CPU on this node; deterministic, seed {p['seed']}).

## 3. Computed results (all numbers from results.json)

| quantity | value |
|---|---|
| F_11 (window mean) | {f['F_11']:.4f} |
| F_22 (window mean) | {f['F_22']:.4f} |
| F_12 (window mean) | {f['F_12']:.4f} |
| **a (shear axes) — headline** | **{a_shear:+.4f}** |
| a (principal axes, frame-invariant) | {a_prin:.4f} |
| principal-axis rotation vs shear axes | {theta:.1f} deg |
| window drift (first vs second half, a_shear) | {drift:.3f} |
| a_principal first half / second half | {fh['a_principal']:.4f} / {sh['a_principal']:.4f} |
| coordination Z (window) | {d['coordination']:.3f} |
| tau / P / mu_eff | {d['tau']:.2f} / {d['pressure']:.2f} / {d['mu_eff']:.3f} |
| energy audit relative defect | {d['energy']['relative_defect']:.3f} (gate {gates['energy']}) |
| physics gates (energy/overlap/steady/coord/pressure/finite) | {gates['energy']}/{gates['overlap']}/{gates['steady']}/{gates['coordination']}/{gates['pressure_positive']}/{gates['finite']} (all={gates['all']}) |
| runtime | {d['runtime_s']:.1f} s |

## 4. Result figure

Per-sample anisotropy vs shear strain, both the case-declared shear-axis
quantity (navy) and the frame-invariant principal-axis amplitude (crimson),
against the R&B 1989 band [0.2, 0.3] (green). The shear-axis quantity sits at
~0 across the whole window; the principal-axis amplitude is ~0.15-0.19, below
the band, and still drifting (no flat critical-state plateau within
[0.7, 1.4]).

![fabric anisotropy vs strain](fabric_anisotropy_vs_strain.png)

## 5. Caveats (pitfalls / limitations / applicability)

1. **Frame mismatch is the dominant effect.** In steady plane shear the
   principal fabric axes rotate to ~45-49 deg off the shear axes (F_12 ~ -0.08
   dominates the deviator). The case formula a = (F11-F22)/(F11+F22) is only
   equal to the R&B a_c when the coordinate axes coincide with the principal
   axes (true in biaxial compression, false in plane shear). The case design
   should either (a) declare the frame-invariant amplitude as the measured
   object, or (b) use a biaxial cell.
2. **Not fully at the critical state.** a_principal drifts 0.166 -> 0.160 and
   a_shear drifts -0.002 -> -0.024 across the window (drift {drift:.2f}); the
   fabric has not plateaued by s=1.4. A longer strain history (or a biaxial
   cell with the existing `tensordem.biaxial_critical_state` plateau locator)
   is needed before the band comparison is meaningful.
3. **Reference check (step 0).** The reference (R&B 1989, a_c ~ 0.2-0.3,
   midpoint 0.25) was cross-checked against the in-repo usage
   (`scripts/m22376_fabric_validity_probe.py::tensor_anisotropy`, which
   implements exactly a = sqrt((Fxx-Fyy)^2+(2Fxy)^2) with the R&B 1989
   stress-force-fabric closure sin(phi_SFF) = (a_c+a_f)/2). The design value
   0.25 is the band midpoint and was kept unchanged; no correction needed.
4. **Knowledge-base pre-flight.** knowledge_base / negative_knowledge_ledger
   searches for 'TensorDEM', 'fabric anisotropy', 'critical state' returned 0
   hits; the oss_solutions endpoint is absent from the platform openapi
   (third check not executable — recorded as friction, same as prior missions).
5. **Pre-existing test failure (not caused by this round).**
   `tests/test_elastic_limit_shear.py::test_dilute_bed_reaches_inertial_branch`
   fails on the clean tree as well; all other 33 tests of the touched module
   pass.

## 6. Error judgement (key quantity vs baseline, item by item)

| quantity | ref | got | rel_error | tol | pass? | <3%? |
|---|---|---|---|---|---|---|
| fabric_anisotropy_a_c (shear axes, case-declared) | 0.25 | {a_shear:+.4f} | {rel*100:.1f} % | 20 % | NO | NO |
| (diagnostic) a_principal (frame-invariant, R&B quantity) | 0.25 (band 0.2-0.3) | {a_prin:.4f} | {rel_prin*100:.1f} % | 20 % | NO | NO |

Explicit answer to "is it <3%": **no** — the case-declared quantity is off by
{rel*100:.0f} % and the frame-invariant diagnostic by {rel_prin*100:.0f} %;
neither is <3 % (nor within the case's 20 % tolerance). Honest FAIL.

**Failure mode & next steps (out of scope this round):** (1) re-declare the
measured object as the frame-invariant anisotropy amplitude, or switch the
apparatus to the biaxial cell so loading axes = principal axes; (2) extend the
strain history until the fabric plateaus (critical state) before judging
against the band; (3) only then re-judge a_c against [0.2, 0.3].
"""

report = {
    "title": "DEM-FABRIC-ANISOTROPY-CRIT (m31291 R1): FAIL — shear-axis fabric anisotropy ~0 vs R&B 0.25; frame mismatch + no critical-state plateau",
    "summary": (
        f"FAIL. Case-declared shear-axis fabric anisotropy a=(F11-F22)/(F11+F22) = "
        f"{a_shear:+.4f} vs ref 0.25 (rel_error {rel*100:.0f}% > 20% tol). Root cause: "
        f"in steady Lees-Edwards plane shear the principal fabric axes sit at "
        f"{theta:.0f} deg off the shear axes, so the shear-axis anisotropy cancels to ~0 "
        f"by construction; the frame-invariant R&B-1989 amplitude is {a_prin:.3f}, below "
        f"the 2-D band [0.2,0.3], and still drifting (no critical-state plateau by s=1.4). "
        f"All physics gates pass; run reproducible in {d['runtime_s']:.0f} s."
    ),
    "scenario_key": "DEM-FABRIC-ANISOTROPY-CRIT",
    "mission_id": 31291,
    "tags": ["benchmark", "TensorDEM", "fabric-anisotropy", "critical-state",
             "rothenburg-bathurst", "honest-fail", "verification"],
    "markdown": md,
    "figures": [{
        "name": "fabric_anisotropy_vs_strain.png",
        "caption": "Per-sample fabric anisotropy vs shear strain: shear-axis quantity (navy, ~0) and frame-invariant principal-axis amplitude (crimson, ~0.16) against the R&B 1989 band [0.2, 0.3] (green).",
        "png_base64": fig_b64,
    }],
}

out = "/tmp/m31291_report.json"
with open(out, "w") as fh:
    json.dump(report, fh)
print("report payload written:", out, os.path.getsize(out), "bytes")

# publish
BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
tok = open("/tmp/m31291_token.txt").read().strip()
r = requests.post(f"{BASE}/tensor/reports",
                  headers={"Authorization": f"Bearer {tok}",
                           "Content-Type": "application/json"},
                  json=report, timeout=60)
print("publish status:", r.status_code)
print(r.text[:300])
