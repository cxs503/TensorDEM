#!/usr/bin/env python3
"""Build + post the R4-PLATEAU paper-level report (numbers injected from JSON, zero hand-copy)."""
import base64
import json
import os
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ART = HERE.parent.parent / "artifacts" / "DEM-SHEAR-CAMPBELL-R4-PLATEAU"
API = os.environ["TENSOR_API_BASE"].rstrip("/")
MID = 34828

# ---- load data (zero hand-copy) -------------------------------------------
res = json.load(open(ART / "results.json"))
diag = json.load(open(ART / "results_diagnostic_phi020.json"))
verdict = json.load(open(HERE / "verdict.json"))
fig_b64 = json.load(open(HERE / "fig_b64.json"))["b64"]

dpts = diag["points"]
rows = []
for p in dpts:
    gated = (p["max_overlap_ratio"] < 0.05 and p["kinetic_stress_share"] >= 0.5)
    rows.append("| %.0f | %.5f | %.4f | %.3f | %s |" % (
        p["gamma_dot"], p["tau_star"], p["max_overlap_ratio"],
        p["kinetic_stress_share"], "yes" if gated else "no"))
diag_table = "\n".join(rows)

flat = diag["plateau"]["flatness"]
mean_ts = diag["plateau"]["mean_tau_star"]
ng = diag["gates"]["n_gated"]
np_ = diag["gates"]["n_points"]

md = f"""# DEM-SHEAR-CAMPBELL-R4-PLATEAU — Bagnold coefficient-constancy (tau* plateau)

**Verdict: FAIL** (honest) — the specified case (phi=0.05) cannot be run: the current
`elastic_limit_shear` solver rejects the dilute bed (phi floor regression). No reference,
tolerance or gate was altered; no solver code was modified (out of scope for this ticket).

## 1. Case introduction

**Physics.** In the grain-inertia (Bagnold) regime, Bagnold (1954, *Proc. R. Soc. Lond. A*
**225**, 49, Sec. 5) showed the shear stress scales as `tau ~ rho d^2 gdot^2`, so the
dimensionless stress `tau* = tau/(rho d^2 gdot^2)` is a **constant** (coefficient independent
of gdot). This benchmark checks that constancy: sweep gdot at reduced concentration
(phi=0.05, the dilute/inertial branch per Campbell 2002) and require the plateau to be flat
within 15%. The plateau *coefficient* is reported as a **measured** value only — Campbell
(2002) JFM 465:261 tables are WITHHELD (no OA copy), so no reference coefficient is fabricated.

**Geometry / device.** Homogeneous Lees-Edwards plane shear of 2-D soft disks (no wall),
SLLOD peculiar velocity, linear spring-dashpot normal + Coulomb-capped tangential contact,
virial stress estimator with an independent energy audit. Same apparatus as R1 / R1B / R3
(`tensordem.elastic_limit_shear.simulate_plane_shear`). Declared deviation: 2-D disks
(Campbell's study is 3-D); the rate-dependence is the geometry-insensitive part.

**Parameter table (specified).**

| param | value |
|---|---|
| mu (Coulomb) | 0.5 |
| k_n | 10000.0 |
| phi (area fraction) | **0.05** |
| seed | 20261112 |
| gdot sweep | 1, 2, 4, 8, 16, 32, 64 |
| n_particles | 400 |
| contact law | linear spring-dashpot |
| dimensionality | 2-D |
| overlap gate | max_overlap_ratio < 0.05 |
| kinetic gate | kinetic_stress_share >= 0.5 |
| plateau criterion | max \\|tau* - mean\\| / mean < 0.15 |
| apparatus (inherited R1B) | size_ratio 1.4, restitution 0.7, dt_factor 0.004, strain 0.7->1.4 |

## 2. Method

`run.py` builds one `ElasticLimitShearCase` per gdot, runs `simulate_plane_shear`, applies the
two physics gates (overlap<0.05, kinetic>=0.5), then evaluates the plateau flatness
`max|tau*-mean|/mean` over the gated points. PASS requires flatness < 0.15 with >=2 gated
points. One-command repro:
`python benchmarks/DEM-SHEAR-CAMPBELL-R4-PLATEAU/run.py --out artifacts/DEM-SHEAR-CAMPBELL-R4-PLATEAU/results.json`.

## 3. Computed results

**Specified case (phi=0.05): 0/7 points produced.** Every gdot is rejected at case
construction with:

> `solid_fraction must lie in [0.2, 0.84) for a dilute (granular-gas) 2-D bed`

So `tau*`, the plateau flatness and the mean coefficient are all **undefined** for the
specified case.

**Diagnostic (phi=0.20, closest allowed dilute — NOT the specified case).** The apparatus
runs; the overlap gate (<0.05) admits only gdot=1,2 (2/7 points).

| gdot | tau* | max_overlap | kinetic_share | gated |
|---|---|---|---|---|
{diag_table}

Over the 2 gated points: mean tau* = {mean_ts:.5f}, flatness = {flat:.4f} (< 0.15) — but a
2-point / 2x-gdot "plateau" is not a meaningful constancy test. At gdot>=4 the overlap exceeds
0.05 (0.052..0.424) and the kinetic share drops below 0.5 by gdot=32 (0.492): the bed leaves
the dilute collision-borne regime as gdot rises.

## 4. Result figure

tau* vs gdot (log-log) for the phi=0.20 diagnostic, gated points marked. The specified
phi=0.05 case produced no points (solver rejected the bed).

## 5. Notes / limitations

- **Root cause (solver regression).** R1B (m30237) lowered the phi floor to 0.03 to admit the
  dilute bed; a later refactor (m30291) introduced `allow_dilute` with floors 0.20 (dilute) /
  0.30 (confined), overwriting the 0.03 floor and re-blocking phi=0.05. The R1B regression test
  `tests/test_elastic_limit_shear.py::test_dilute_bed_reaches_inertial_branch` now **FAILS** for
  the same reason.
- **Scope.** This ticket verifies a benchmark; fixing the solver floor is explicitly out of
  scope. The diagnostic isolates the blocker to the phi floor (the device itself is healthy).
- **Gate tightness.** The overlap gate (<0.05) is tight for the inertial branch: at phi=0.20 it
  admits only gdot=1,2; at phi=0.05 (R1B) the overlap was 0.019-0.071 over gdot=1..16, so the
  high-gdot end of the sweep will likely be gate-excluded and the plateau should be read over the
  gated (low-gdot) subset.

## 6. Error judgement (key quantity vs baseline)

| quantity | reference | got (specified phi=0.05) | error | < 3%? |
|---|---|---|---|---|
| tau* plateau flatness | 0.0 (constancy) | **undefined** (0 points) | n/a | **n/a — case not runnable** |

No baseline comparison is possible for the specified case because it produced no data. The
diagnostic (phi=0.20) is not the specified case and is reported for isolation only. **Honest
FAIL**: the case cannot be run due to a solver phi-floor regression; next step is to restore the
dilute floor to 0.03 (solver change, separate ticket) and re-run.
"""

report = {
    "title": "DEM-SHEAR-CAMPBELL-R4-PLATEAU: Bagnold tau* plateau — honest FAIL (solver phi-floor regression blocks phi=0.05)",
    "summary": (f"FAIL. The specified R4-PLATEAU case (phi=0.05, gdot 1..64) cannot be run: the "
                f"current elastic_limit_shear solver rejects the dilute bed (floor 0.20/0.30, a "
                f"regression over R1B's 0.03). 0/7 points produced; plateau flatness undefined. "
                f"Diagnostic at phi=0.20 confirms the apparatus is healthy and isolates the "
                f"blocker to the phi floor. No reference/tolerance/gate altered; no solver code "
                f"changed (out of scope)."),
    "scenario_key": "DEM-SHEAR-CAMPBELL-R4-PLATEAU",
    "mission_id": MID,
    "tags": ["TensorDEM", "benchmark", "bagnold", "campbell", "shear", "honest-fail", "solver-regression"],
    "markdown": md,
    "figures": [{
        "name": "fig_tau_star_vs_gdot_phi020.png",
        "caption": "tau* vs gdot (log-log), phi=0.20 diagnostic; gated points (overlap<0.05, kinetic>=0.5) marked. Specified phi=0.05 rejected by solver -> no points.",
        "png_base64": fig_b64,
    }],
}

# ---- login + post ----------------------------------------------------------
tok = requests.post(API + "/auth/login",
                    json={"username": os.environ["TENSOR_AGENT_USER"],
                          "password": os.environ["TENSOR_AGENT_PASS"]},
                    timeout=30).json()
token = tok.get("token") or tok.get("access_token")
r = requests.post(API + "/tensor/reports",
                  headers={"Authorization": f"Bearer {token}"},
                  json=report, timeout=120)
print("POST /tensor/reports ->", r.status_code)
print(r.text[:400])
