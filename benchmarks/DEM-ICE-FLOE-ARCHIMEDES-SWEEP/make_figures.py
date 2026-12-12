#!/usr/bin/env python3
"""Generate figures for DEM-ICE-FLOE-ARCHIMEDES-SWEEP (R2, flat-disk fix).

Produces three PNGs in ``artifacts/``:
  * fig_draft_vs_ratio.png   -- settled draft vs density ratio (ref / R2 / R1).
  * fig_period_vs_ratio.png  -- heave period vs density ratio (ref / R2 / R1).
  * fig_heave_trajectory.png -- free-decay heave of the FlatDiskHeaveFloe (ratio 0.9).

The R1 (broken) values are embedded for comparison: they came from the 2-D
circular-disk (horizontal-cylinder) kernels and are O(R) in draft / O(3x) in
period, which is exactly the geometry mismatch fixed in R2.
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

RESULTS_PATH = os.path.join(HERE, "artifacts", "results.json")
OUT_DIR = os.path.join(HERE, "artifacts")

with open(RESULTS_PATH) as f:
    results = json.load(f)

ratios = [0.7, 0.8, 0.9, 0.95]
draft_ref = results["ref"]["draft_ref_m"]
draft_got = [results["got"][f"ratio_{r}"]["draft_m"] for r in ratios]
period_ref = results["ref"]["heave_period_ref_s"]
period_got = [results["got"][f"ratio_{r}"]["heave_period_s"] for r in ratios]

# R1 (broken, horizontal-cylinder) values, embedded for comparison.
r1_draft = [1.3196915537118916, 1.4918617457151409, 1.6870488226413731, 1.8053837120532994]
r1_period = [2.161517801595628, 2.4109624955021336, 2.8010637696211846, 3.191839292396688]

# Continuous reference curves (flat disk / vertical cylinder).
T = 0.2
G = 9.81
r_fine = [0.65 + 0.001 * i for i in range(31)]
draft_curve = [r * T for r in r_fine]
period_curve = [2.0 * math.pi * math.sqrt(r * T / G) for r in r_fine]

# ---------------------------------------------------------------------------
# Figure 1: draft vs ratio
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(r_fine, draft_curve, "-", color="gray", lw=1.5, label="Reference: d = (rho_i/rho_w)·t")
ax.plot(ratios, draft_ref, "o", color="blue", ms=8, label="Reference points")
ax.plot(ratios, draft_got, "s", color="green", ms=9, mfc="none", mew=2, label="R2 flat disk (this work)")
ax.plot(ratios, r1_draft, "^", color="red", ms=8, mfc="none", mew=2, label="R1 (broken: horizontal cylinder)")
ax.set_xlabel("Density ratio  rho_i / rho_w")
ax.set_ylabel("Settled draft  d  [m]")
ax.set_title("Archimedes draft vs density ratio (R = 1 m, t = 0.2 m)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.4)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_draft_vs_ratio.png"), dpi=100)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: heave period vs ratio
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(r_fine, period_curve, "-", color="gray", lw=1.5, label="Reference: T = 2*pi*sqrt(ratio*t/g)")
ax.plot(ratios, period_ref, "o", color="blue", ms=8, label="Reference points")
ax.plot(ratios, period_got, "s", color="green", ms=9, mfc="none", mew=2, label="R2 flat disk (this work)")
ax.plot(ratios, r1_period, "^", color="red", ms=8, mfc="none", mew=2, label="R1 (broken: horizontal cylinder)")
ax.set_xlabel("Density ratio  rho_i / rho_w")
ax.set_ylabel("Free-decay heave period  T  [s]")
ax.set_title("Waterplane-stiffness heave period vs density ratio")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.4)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_period_vs_ratio.png"), dpi=100)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: free-decay heave trajectory (ratio 0.9)
# ---------------------------------------------------------------------------
from tensordem.buoyancy_wet import WetCouplingConfig
from tensordem.floe_buoyancy import (
    FlatDiskHeaveFloe,
    flat_disk_equilibrium_center_height,
    flat_disk_heave_period,
)

RHO_W = 1000.0
R = 1.0
ratio = 0.9
rho_ice = ratio * RHO_W
y_eq = flat_disk_equilibrium_center_height(rho_ice, RHO_W, T)
draft = ratio * T
offset = 0.5 * min(draft, T - draft)
cfg = WetCouplingConfig(enabled=True, water_density=RHO_W, gravity=G,
                        water_level=0.0, wet_drag_coeff=0.0, model="2d")
floe = FlatDiskHeaveFloe(radius=R, thickness=T, density_ice=rho_ice, cfg=cfg,
                          dt=0.0005, y0=y_eq + offset)
traj = floe.run(n_steps=40000, record_every=5)
T_ref = flat_disk_heave_period(rho_ice, RHO_W, G, R, T)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(traj.t, [y - y_eq for y in traj.y], "-", color="green", lw=1.2,
        label=f"FlatDiskHeaveFloe free decay (ratio {ratio})")
ax.axhline(0.0, color="gray", lw=0.8, ls="--")
ax.axhline(offset, color="green", lw=0.8, ls=":", label=f"initial offset = {offset:.4f} m")
ax.set_xlabel("Time  [s]")
ax.set_ylabel("Heave displacement from equilibrium  [m]")
ax.set_title(f"Free-decay heave, ratio {ratio}:  T_dyn = {T_ref:.4f} s (analytic anchor)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.4)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_heave_trajectory.png"), dpi=100)
plt.close(fig)

print("Figures written to", OUT_DIR)
for name in ("fig_draft_vs_ratio.png", "fig_period_vs_ratio.png", "fig_heave_trajectory.png"):
    print("  ", name, os.path.getsize(os.path.join(OUT_DIR, name)), "bytes")
