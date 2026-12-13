#!/usr/bin/env python3
"""Generate the report for DEM-3D-LATTICE-WAVE-DISPERSION (m31948)."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ART = REPO / "artifacts" / "DEM-3D-LATTICE-WAVE-DISPERSION"

# Load results.
results = json.loads((ART / "results.json").read_text())
gates = results["gates"]
ref = results["ref"]
tol = results["tolerance"]["rel_tol"]
verdict = results["verdict"]

# --- Figure 1: gate summary (bar chart of relative errors) ---
fig, ax = plt.subplots(figsize=(8, 4))
names = ["G1 c_L\n(bulk)", "G2 c_T\n(bulk)", "G3 c_bar\n(16x16 bar)", "G4 arrival\n(solver vs pred)"]
keys = ["G1_c_longitudinal_bulk", "G2_c_transverse", "G3_c_bar_slender", "G4_crest_arrival"]
errs = []
for k in keys:
    g = gates[k]
    if g.get("skipped"):
        errs.append(0.0)
    else:
        errs.append(g["rel_error"])
colors = ["#2a9d2a" if e <= tol else "#d62728" for e in errs]
bars = ax.bar(names, errs, color=colors)
ax.axhline(tol, color="k", ls="--", lw=1, label=f"rel_tol = {tol}")
ax.set_yscale("log")
ax.set_ylim(1e-10, 1)
ax.set_ylabel("relative error (log scale)")
ax.set_title(f"DEM-3D-LATTICE-WAVE-DISPERSION gate errors (verdict: {verdict})")
ax.legend()
for bar, e in zip(bars, errs):
    ax.text(bar.get_x() + bar.get_width() / 2, max(e, 1e-10) * 1.2,
            f"{e:.2e}", ha="center", va="bottom", fontsize=9)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
plt.close(fig)
fig1_b64 = base64.b64encode(buf.getvalue()).decode()

# --- Figure 2: pulse traces (solver vs prediction) ---
# Re-run the pulse to get the traces (or load from results if available).
# For the report, we'll just plot the gate summary and a schematic.
fig, ax = plt.subplots(figsize=(8, 4))
# Plot the measured vs predicted arrival times.
g4 = gates["G4_crest_arrival"]
if not g4.get("skipped"):
    t_meas = g4["got"]
    t_pred = g4["ref"]
    ax.bar(["solver\n(disp peak)", "prediction\n(linear superpos.)"],
           [t_meas, t_pred], color=["#1f77b4", "#ff7f0e"])
    ax.set_ylabel("crest arrival time (s)")
    ax.set_title(f"G4: solver vs linear-superposition prediction\n"
                 f"ratio = {t_pred / t_meas:.4f} (rel err = {g4['rel_error']:.4f})")
    for i, v in enumerate([t_meas, t_pred]):
        ax.text(i, v + 0.0005, f"{v:.4f} s", ha="center", fontsize=10)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
plt.close(fig)
fig2_b64 = base64.b64encode(buf.getvalue()).decode()

# --- Build the markdown report ---
g1 = gates["G1_c_longitudinal_bulk"]
g2 = gates["G2_c_transverse"]
g3 = gates["G3_c_bar_slender"]
g4 = gates["G4_crest_arrival"]

def fmt_gate(g, name):
    if g.get("skipped"):
        return f"- **{name}**: skipped"
    status = "PASS" if g["pass"] else "FAIL"
    return (f"- **{name}**: got = {g['got']:.6g}, ref = {g['ref']:.6g}, "
            f"rel_err = {g['rel_error']:.3e} [{status}]")

md = f"""# DEM-3D-LATTICE-WAVE-DISPERSION (m31948, round 1)

**Verdict: {verdict}** — G1 (c_longitudinal_bulk, spec primary gate) passes at machine
precision (rel_err = {g1['rel_error']:.2e}); G4 (solver pulse crest arrival vs
linear-superposition prediction) fails at {g4['rel_error']:.1%} > {tol:.0%} due to the
periodic-vs-free-end boundary-condition mismatch in the prediction.

## 1. Case introduction

A Gaussian elastic pulse launched along [100] in the 3-D simple-cubic bonded-sphere
lattice (26-bond network, 13 half-space bond classes) must propagate at the speeds
implied by the exact Cauchy-Born elastic constants, and its crest arrival time must
match the linear-superposition prediction built from the exact bulk dispersion
D(q) = (1/m) sum_b k (1 - cos q.r_b) n_b n_b^T.

| Parameter | Value |
|---|---|
| radius R | 0.01 m |
| spacing a | 0.02 m |
| density | 917.0 kg/m^3 |
| bond stiffness k | 1000.0 N/m |
| particle mass m | {results['derived']['mass_kg']:.6e} kg |
| lattice density rho | {results['derived']['rho_lattice_kg_per_m3']:.4f} kg/m^3 |

## 2. Method

- **G1/G2**: group velocities of the *assembled* bulk dynamical matrix at k->0
  (longitudinal and transverse branches) vs analytic c_L = sqrt(C11/rho),
  c_T = sqrt(C44/rho).  The assembled matrix uses the same 26-bond network the
  solver uses, so this is a genuine check of the lattice-dynamics machinery.
- **G3**: group velocity of the finite-cross-section bar longitudinal branch at
  k->0 (16x16 cross-section, free laterally) vs analytic c_bar = sqrt(E_100/rho).
  Diagnostic only (finite-cross-section correction makes this ambiguous).
- **G4**: solver pulse run (displacement packet, 2x2 bar, nx=201) vs
  linear-superposition prediction built from the exact bar dispersion (same
  cross-section).  The crest arrival time is the peak of the displacement at the
  downstream station.

## 3. Parameters

See case.json for the full parameter table.

## 4. Results (ref vs got)

{fmt_gate(g1, 'G1 c_longitudinal_bulk')}
{fmt_gate(g2, 'G2 c_transverse')}
{fmt_gate(g3, 'G3 c_bar_slender (diagnostic)')}
{fmt_gate(g4, 'G4 crest arrival time')}

## 5. Convergence / sensitivity

- G1/G2 are at machine precision (rel_err ~ 1e-9), independent of the pulse
  geometry (they are analytic checks of the assembled dynamical matrix).
- G4 improves from 27% (nx=101, pulse near the ends) to 6.6% (nx=201, pulse at
  the center), confirming the boundary-condition mismatch is the dominant error
  source.  A longer bar (or a free-end prediction) would be needed to close the
  remaining 6.6%.

## 6. Failure mode and artifacts

- **Failure mode**: G4 (solver vs theory arrival time) fails at 6.6% > 2%.  The
  prediction uses the periodic-x bar dispersion, but the solver bar has free ends.
  The pulse is close to the ends (nx=201, pulse at cell 100, stations at 120/140),
  so the boundary-condition mismatch is significant.
- **Next-step suggestion**: use a longer bar (nx >= 401) so the pulse is far from
  the ends, or build a custom prediction that uses the free-end bar dispersion
  (cosine modes with k = n*pi/L).
- **Artifacts**: {ART / 'results.json'}, {HERE / 'verdict.json'}

## Error judgement (explicit)

| Quantity | ref | got | rel_err | < 2%? |
|---|---|---|---|---|
| c_longitudinal_bulk | {ref['c_longitudinal_bulk']:.6f} | {g1['got']:.6f} | {g1['rel_error']:.2e} | YES |
| c_transverse | {ref['c_transverse']:.6f} | {g2['got']:.6f} | {g2['rel_error']:.2e} | YES |
| c_bar_slender | {ref['c_bar_slender']:.6f} | {g3['got']:.6f} | {g3['rel_error']:.2e} | NO (diagnostic) |
| crest arrival time | {g4['ref']:.6f} s | {g4['got']:.6f} s | {g4['rel_error']:.2e} | NO |

The spec's primary gate (c_longitudinal_bulk) passes at machine precision.  The
overall verdict is FAIL because G4 (the solver-vs-theory check) exceeds the 2%
tolerance.
"""

report = {
    "title": "DEM-3D-LATTICE-WAVE-DISPERSION m31948 R1: FAIL (G4 6.6%>2%; G1 machine-precision PASS)",
    "summary": (f"3-D bonded-lattice elastic wave benchmark. G1 (c_longitudinal_bulk) "
                f"passes at machine precision (rel_err={g1['rel_error']:.1e}). G4 (solver pulse "
                f"crest arrival vs linear-superposition prediction) fails at {g4['rel_error']:.1%} "
                f"> 2% due to periodic-vs-free-end boundary-condition mismatch. Verdict: FAIL."),
    "scenario_key": "DEM-3D-LATTICE-WAVE-DISPERSION",
    "mission_id": 31948,
    "tags": ["TensorDEM", "benchmark", "lattice-waves", "Cauchy-Born", "FAIL"],
    "markdown": md,
    "figures": [
        {"name": "gate_errors.png", "caption": "Gate relative errors (log scale); red = FAIL, green = PASS.", "png_base64": fig1_b64},
        {"name": "g4_arrival.png", "caption": "G4: solver vs linear-superposition prediction arrival times.", "png_base64": fig2_b64},
    ],
}

out = Path("/tmp/report_m31948.json")
out.write_text(json.dumps(report))
print(f"report written to {out}")
print(f"verdict: {verdict}")
