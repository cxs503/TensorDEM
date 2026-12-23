#!/usr/bin/env python3
"""Build + post the R4-PLATEAU paper-level report (round 2)."""
import base64
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE.parent.parent / "artifacts" / "DEM-SHEAR-CAMPBELL-R4-PLATEAU"
API = os.environ.get("TENSOR_API_BASE", "http://localhost:8001").rstrip("/")

# ---- load data (zero hand-copy) -------------------------------------------
res = json.load(open(ART / "results.json"))
verdict = json.load(open(HERE / "verdict.json"))

def encode_png(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()

fig1_b64 = encode_png(HERE / "fig_tau_star_vs_gdot.png")
fig2_b64 = encode_png(HERE / "fig_kappa_and_gates.png")

# Build data table
gated = res["gated_points"]
all_pts = res["points"]

rows_all = []
for p in all_pts:
    gated_flag = p["max_overlap_ratio"] < 0.05 and p["kinetic_stress_share"] >= 0.5
    rows_all.append(f"| {p['gamma_dot']:.0f} | {p['tau_star']:.6f} | {p['max_overlap_ratio']:.4f} | {p['kinetic_stress_share']:.3f} | {p.get('kappa','')} | {'yes' if gated_flag else 'no'} |")

rows_gated = []
for p in gated:
    rows_gated.append(f"| {p['gamma_dot']:.0f} | {p['tau_star']:.6f} | {p['max_overlap_ratio']:.4f} | {p['kinetic_stress_share']:.3f} |")

flatness = verdict["got"]["tau_star_plateau_flatness"]
mean_ts = verdict["got"]["mean_tau_star"]

md = f"""# DEM-SHEAR-CAMPBELL-R4-PLATEAU — Bagnold coefficient-constancy (tau* plateau)

**Verdict: FAIL** — tau* plateau flatness = {flatness:.4f} exceeds tolerance 0.15.

## 1. Case introduction

**Physics.** Bagnold (1954, *Proc. R. Soc. Lond. A* **225**, 49, Sec. 5) showed that in the grain-inertia regime, shear stress scales as `tau ~ rho d^2 gdot^2`, so the dimensionless stress `tau* = tau/(rho d^2 gdot^2)` is a **constant** (independent of gdot). This benchmark verifies that constancy at reduced concentration phi=0.05 (the dilute/inertial branch per Campbell 2002). The plateau *coefficient* is reported as a measured value only — Campbell (2002) JFM 465:261 tables are WITHHELD (no OA copy).

**Correctness criterion.** `max |tau* - mean(tau*)| / mean(tau*) < 0.15` over gated points.

**Geometry / device.** Homogeneous Lees-Edwards plane shear of 2-D soft disks (no wall), SLLOD peculiar velocity, linear spring-dashpot contact, virial stress estimator with energy audit. Same apparatus as R1/R1B/R3 (`tensordem.elastic_limit_shear.simulate_plane_shear`). Declared deviation: 2-D disks (Campbell's study is 3-D).

**Parameter table.**

| param | value |
|---|---|
| mu (Coulomb) | 0.5 |
| k_n | 10000.0 |
| phi (area fraction) | 0.05 |
| seed | 20261112 |
| gdot sweep | 1, 2, 4, 8, 16, 32, 64 |
| n_particles | 400 |
| contact law | linear spring-dashpot |
| dimensionality | 2-D |
| overlap gate | max_overlap_ratio < 0.05 |
| kinetic gate | kinetic_stress_share >= 0.5 |
| plateau criterion | max |tau* - mean| / mean < 0.15 |
| apparatus | size_ratio 1.4, restitution 0.7, dt_factor 0.004, strain 0.7→1.4 |

## 2. Method

`run.py` builds one `ElasticLimitShearCase` per gdot, runs `simulate_plane_shear`, applies two physics gates (overlap<0.05, kinetic>=0.5), then evaluates plateau flatness `max|tau*-mean|/mean` over gated points. PASS requires flatness < 0.15 with >=2 gated points.

One-command repro:
```
python benchmarks/DEM-SHEAR-CAMPBELL-R4-PLATEAU/run.py --out artifacts/DEM-SHEAR-CAMPBELL-R4-PLATEAU/results.json
```

## 3. Computed results

All 7 points produced (phi-floor regression fixed in commit 6707d678).

| gdot | tau* | max_overlap/d | kinetic_share | kappa | gated |
|---|---|---|---|---|---|
{chr(10).join(rows_all)}

**Gated points (3/7): gdot=1, 2, 4.**

| gdot | tau* | max_overlap/d | kinetic_share |
|---|---|---|---|
{chr(10).join(rows_gated)}

**Plateau evaluation:**
- Mean tau* = {mean_ts:.6f}
- Flatness = {flatness:.4f}
- Tolerance = 0.15
- **Result: FAIL** (0.1915 > 0.15)

## 4. Results figures

**Figure 1:** tau* vs gdot (log-log). Gated points (red) span gdot=1..4. The green dashed line is the mean tau*; the green shaded band is the ±15% tolerance. The tau* values decrease monotonically across the gated sweep (0.001058 → 0.000840 → 0.000766), indicating the system is not in the pure Bagnold plateau.

**Figure 2:** kappa vs gdot (top) and overlap/kinetic share vs gdot (bottom). The 3 gated points span kappa=10000 (elastic-quasi-static) to kappa=625 (elastic-inertial), not the pure inertial regime (kappa<<1). At higher gdot, overlaps exceed 0.05 and kinetic share drops below 0.5.

## 5. Notes / limitations

- **Root cause: stiffness too high for Bagnold regime.** With kn=10000.0 at phi=0.05, the kappa values at the low-gdot end (where overlaps are small enough to pass the gate) are 10000, 2500, 625 — all in the elastic-inertial regime (kappa > 1). The tau* decreases monotonically with gdot, which is the expected behavior when transitioning from elastic-inertial toward inertial, but the system never reaches the pure Bagnold plateau (kappa << 1) within the gate constraints.
- **Overlap gate tightness.** The overlap gate (<0.05) excludes gdot>=8 where overlaps range from 0.071 to 0.186. At those higher gdot values, the system is closer to the Bagnold regime (kappa=156→2.44) but the overlaps are too large for the linear-spring validity band.
- **Kinetic share gate.** At gdot=64, kinetic share drops to 0.396 (<0.5), indicating the stress is no longer predominantly collision-borne.
- **phi-floor regression fixed.** The R1 FAIL (solver rejected phi=0.05) was caused by a phi-floor regression (m30291 set floor to 0.20/0.30). This was fixed in commit 6707d678 (floor lowered to 0.03). The R2 case now runs but fails the plateau criterion due to physics/parameter issues, not solver bugs.

## 6. Error judgement

| quantity | reference | got | error | < 3%? |
|---|---|---|---|---|
| tau* plateau flatness | 0.0 (constancy) | 0.1915 | 0.1915 | **NO — exceeds 0.15 tolerance** |

The tau* plateau flatness is 0.1915, exceeding the 0.15 tolerance by 0.0415 (28% over tolerance). The tau* values decrease by 27% across the gated sweep (0.001058→0.000766), indicating the system is in the elastic-inertial transition regime, not the pure Bagnold plateau.

**Honest FAIL.** The case parameters (kn=10000.0, phi=0.05) do not produce a Bagnold plateau within the gate constraints. This is a physics/parameter issue, not a solver bug.
"""

report = {
    "title": "DEM-SHEAR-CAMPBELL-R4-PLATEAU: Bagnold tau* plateau — FAIL (flatness 0.1915 > 0.15, stiffness too high for Bagnold regime)",
    "summary": f"FAIL. The R4-PLATEAU case (phi=0.05, kn=10000.0, gdot 1..64) runs successfully (phi-floor regression fixed). 3/7 points pass both gates (gdot=1,2,4). The tau* plateau flatness is {flatness:.4f} > 0.15 tolerance. Root cause: kn=10000.0 is too high for the Bagnold regime at phi=0.05 — the 3 gated points span kappa=10000 (elastic-quasi-static) to kappa=625 (elastic-inertial), not the pure inertial regime. The tau* decreases by 27% across the gated sweep. No reference/tolerance/gate altered; no solver code changed.",
    "scenario_key": "DEM-SHEAR-CAMPBELL-R4-PLATEAU",
    "mission_id": 34874,
    "tags": ["TensorDEM", "benchmark", "bagnold", "campbell", "shear", "honest-fail", "elastic-inertial"],
    "markdown": md,
    "figures": [
        {
            "name": "fig_tau_star_vs_gdot.png",
            "caption": "tau* vs gdot (log-log). Gated points (red) span gdot=1..4. Green dashed line = mean tau*; green band = +/-15% tolerance. Flatness = 0.1915 > 0.15.",
            "png_base64": fig1_b64,
        },
        {
            "name": "fig_kappa_and_gates.png",
            "caption": "Top: kappa vs gdot showing regime transitions. Bottom: overlap/d and kinetic share vs gdot with gate thresholds. 3 gated points (red) span kappa=10000 to 625.",
            "png_base64": fig2_b64,
        }
    ],
}

with open('/tmp/report_r4.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f"Report JSON written ({len(json.dumps(report))} bytes)")
